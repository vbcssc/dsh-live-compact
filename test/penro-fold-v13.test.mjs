import assert from "node:assert/strict";
import test from "node:test";
import { createAssistantMessage, createToolResultMessage, createUserMessage } from "@deepseek-ai/dsh-llm";
import { SessionEstimators, resolveModelConservatism } from "../penro-policy.js";
import { policySettings, resolvePreset } from "../penro-presets.js";
import { readable, recoverBody } from "../penro-structure-view.js";
import { archive, loadArchive } from "../penro-vault.js";
import { outerCall, persist, setup } from "./helpers/hybrid.mjs";

const urgent = { contextWindow: 3000 };
const sourceText = (label) => `${label}\n` + "Retained evidence and constraints. ".repeat(600);
const view = (x) => x.session.surface.nodes.map((seq) => x.session.deriveEventMessage(x.session.eventAt(seq)));
const textOf = (message) => message.content.filter((block) => block.type === "text").map((block) => block.text).join("\n");

function addSummary(x, text) {
  return x.append("user/message", createUserMessage({
    source: { kind: "spine-checkpoint", compactionId: "prior-" + x.session.seq },
    content: [{ type: "text", text: "Archived context" }, { type: "text", text }],
  }), { surfaceOp: "append" });
}

async function summaries(t, config = {}, count = 1) {
  const x = await setup(t, { localCut: false, ...config });
  const sources = [];
  for (let i = 0; i < count; i++) {
    x.begin("request " + i);
    sources.push(addSummary(x, sourceText("Summary " + i)));
    x.end();
  }
  x.begin("Continue with exact constraints");
  return { ...x, sources };
}

function emit(x, event) {
  x.ctx.emit("session/event", x.session, event);
}

function readRound(x, id, name, args, isError = false) {
  const position = x.nextStep();
  x.append("step/start", position);
  const call = { type: "tool-call", id, name, arguments: JSON.stringify(args) };
  const assistant = x.append("assistant/message", {
    ...position, stream: [], message: createAssistantMessage({ source: x.agent.options, content: [call] }),
  }, { surfaceOp: "append" });
  emit(x, assistant);
  x.append("tool/call", { ...position, callId: id, name, arguments: call.arguments });
  const result = x.append("tool/result", { ...position,
    message: createToolResultMessage({ callId: id, isError, content: [{ type: "text", text: isError ? "unavailable" : "evidence" }] }),
  }, { surfaceOp: "append" });
  emit(x, result);
  x.append("step/end", position);
  return { assistant, result };
}

test("v13: presets freeze paper parameters and DeepSeek Flash defaults", async (t) => {
  assert.equal(resolvePreset(), "latest");
  assert.equal(resolvePreset("vnext"), "latest");
  assert.equal(policySettings({}, 2).lambda, 2);
  assert.deepEqual(policySettings({ preset: "paper-v1", lambda: 9, activeWorkHysteresis: 12, rentCost: () => 1 }), {
    preset: "paper-v1", lambda: 1, activeWorkHysteresis: 2, rentCost: undefined,
  });
  for (const model of ["deepseek-v4-flash", "vendor/DeepSeekV5Flash", "deepseek-custom-fastflash"])
    assert.equal(resolveModelConservatism(model).lambda, 2);
  assert.equal(resolveModelConservatism("deepseek-v4-pro").lambda, 1);
  const x = await setup(t, { penroPreset: "vnext", activeWorkHysteresis: 3.5 });
  x.begin();
  x.notice({ model: "deepseek-v4-flash", contextWindow: 64000, priceRates: [4, 1, 8] });
  const c = x.controller(), state = x.engine.stateFor(x.agent);
  assert.equal(c.policy.settings.preset, "latest");
  assert.equal(c.policy.settings.lambda, 2);
  assert.equal(c.policy.settings.activeWorkHysteresis, 3.5);
  state.preset = "paper-v1";
  c.refreshPreset(x.agent);
  assert.equal(c.policy.settings.lambda, 1);
  assert.equal(c.policy.settings.activeWorkHysteresis, 2);
  assert.equal(c.contextWindow, 64000);
  assert.deepEqual(c.rates, [4, 1, 8]);
  state.preset = "experimental";
  c.refreshPreset(x.agent);
  assert.equal(c.policy.settings.preset, "experimental");
  assert.equal(c.policy.settings.activeWorkHysteresis, 3.5);
  assert.deepEqual(Object.keys(c.configureOptions).sort(), ["contextWindow", "model", "priceRates"]);
});

test("v13: experimental feedback decays, quiet turns recover tau and carry samples cap at 128", () => {
  const e = new SessionEstimators("experimental");
  e.observeReuse(10, true);
  assert.equal(e.observeReuse(10, true), false, "one archive miss per turn");
  e.onUserTurn();
  const raised = e.getTau(), misses = e.archiveMisses;
  e.onUserTurn();
  assert.ok(e.getTau() < raised && e.getTau() > e.getDonePaybackTau());
  assert.ok(e.archiveMisses < misses);
  for (let sample = 0; sample < 30; sample++) {
    for (let step = 0; step < 600; step++) e.observeStep(step * 100, 12000);
    e.observeCompaction({ kind: "delete", pool: "done", removedTokens: 1000, summaryTokens: 20 });
  }
  assert.equal(e.getCarrySteps(), 128);
  const paper = new SessionEstimators("paper-v1"), latest = new SessionEstimators("latest");
  for (const baseline of [paper, latest]) {
    baseline.observeReuse(10, true);
    const tau = baseline.getTau(), count = baseline.archiveMisses;
    baseline.onUserTurn();
    baseline.onUserTurn();
    assert.equal(baseline.getTau(), tau);
    assert.equal(baseline.archiveMisses, count);
    assert.equal(baseline.getCarrySteps(), Math.round(tau));
  }
});

test("v13: structure view recovers exact JSON, Unicode long lines and marker text", () => {
  const meter = (text) => Math.ceil(Buffer.byteLength(text) / 3);
  for (const raw of [
    ' \n{ "n" : 1e+03, "n":-0, "nested" : [true, {"unicode":"中😀", "s":"a\\nb"}] }\t',
    JSON.stringify({ payload: "𠮷😀中".repeat(6000), list: [1, 2, 3] }),
    "prefix " + "😀\\\"\t".repeat(8000) + " suffix\nlast\n",
    '@@continued 1\n"literal"',
    '@@json-layout [[0,"bad"]]\n{"literal":true}',
    '@@literal-body "literal"',
  ]) {
    const rendered = readable(raw, meter);
    assert.equal(recoverBody(rendered), raw);
    assert.ok(rendered.split("\n").every((line) => meter(line + "\n") <= 2048));
  }
  const tool = readable([{ type: "tool-call", name: "read", arguments: '{"path":"a.json", "limit" : 2}' }], meter);
  assert.match(tool, /^tool: read\n@@json-layout /);
  assert.equal(recoverBody(tool.slice("tool: read\n".length)), '{"path":"a.json", "limit" : 2}');
});

test("v13: null deletion keeps a minimal tombstone, prune and verbatim archive", async (t) => {
  const x = await setup(t, { localCut: false });
  x.begin();
  const raw = JSON.stringify({ key: "😀long evidence ".repeat(5500) });
  x.round("original", raw, "read", { path: "payload.json" });
  x.end();
  x.begin("Continue");
  x.notice(urgent);
  const c = x.controller(), id = [...c.grant.spans.keys()][0];
  const seqs = c.grant.spans.get(id).split(",").map(Number);
  const messages = seqs.map((seq) => x.session.deriveEventMessage(x.session.eventAt(seq)));
  const outer = outerCall(x);
  const { folded } = await x.context({ action: "fold", changes: [{ start_id: id, text: null }] }, outer.exec);
  outer.finish();
  const message = view(x).find((item) => item.source?.foldId === folded[0].slice(5));
  assert.equal(message.content.length, 1);
  assert.equal(textOf(message), `<live_compact_deleted/> [shadow:${folded[0]}]`);
  assert.equal(message.source.isDeleted, true);
  assert.deepEqual(loadArchive(x.session, folded[0]).record.messages, messages);
  assert.ok(loadArchive(x.session, folded[0]).text.includes("@@continued "));
  const prune = x.session.snapshotEvents().findLast((event) => event.type === "compaction/prune");
  assert.deepEqual(prune.data.shadowedSeqs, seqs);
  assert.ok(seqs.every((seq) => !x.session.surface.nodes.includes(seq)));
  assert.equal(c.state.foldDeleteCount, 1);
  assert.ok(c.state.foldSavedTokens > 0);
  assert.ok(c.state.peakTokens >= c.state.foldSavedTokens);
  const saved = await persist(x);
  await saved.reopen();
});

test("v13: nonadjacent summaries transfer deleted evidence to reconciled survivor", async (t) => {
  const x = await summaries(t, {}, 2);
  x.notice(urgent);
  const c = x.controller(), ids = [...c.grant.spans.keys()];
  assert.equal(ids.length, 2);
  const between = x.session.surface.nodes.filter((seq) => seq > x.sources[0].seq && seq < x.sources[1].seq);
  const outer = outerCall(x);
  const reconciled = sourceText("Reconciled current facts") + "New binding fact. ".repeat(200);
  const { folded } = await x.context({ action: "replace", changes: [
    { start_id: ids[0], text: null }, { start_id: ids[1], text: reconciled },
  ] }, outer.exec);
  outer.finish();
  assert.ok(between.every((seq) => x.session.surface.nodes.includes(seq)));
  const survivor = view(x).find((item) => item.source?.foldId === folded[1].slice(5));
  assert.ok(textOf(survivor).includes(reconciled.trim()));
  assert.ok(textOf(survivor).includes(folded[0] + ":catalog"));
  assert.ok(loadArchive(x.session, folded[1]).record.catalog.includes(folded[0] + ":catalog"));
  assert.deepEqual(loadArchive(x.session, folded[0]).record.messages, [x.sources[0].data]);
});

for (const count of [0, 19, 20, 21]) test(`v13: find reports the ${count}-match cap accurately`, async (t) => {
  const x = await setup(t, { localCut: false });
  x.begin();
  for (let i = 0; i < count; i++) x.round("match-" + i, "unique needle " + i);
  x.end();
  x.begin("Current");
  const result = await x.context({ action: "find", queries: ["unique needle"] });
  assert.equal(result.matches.length, Math.min(20, count));
  assert.equal(result.truncated, count >= 20 ? true : undefined);
  if (count === 0) assert.deepEqual(Object.keys(result), ["matches"]);
  else assert.deepEqual(Object.keys(result), count >= 20 ? ["matches", "truncated", "hint"] : ["matches", "hint"]);
  if (count === 0) assert.equal(result.hint, undefined);
  else assert.match(result.hint, /matches\[\]\.id are range IDs for fold\/replace start_id\/end_id, not read targets/);
  if (count >= 20) assert.ok(result.hint.startsWith("Showing first 20 matches; narrow queries to see more. "));
});

for (const count of [20, 21]) test(`v13: paper-v1 keeps its ${count}-match search contract`, async (t) => {
  const x = await setup(t, { localCut: false, penroPreset: "paper-v1" });
  x.begin();
  for (let i = 0; i < count; i++) x.round("paper-match-" + i, "paper needle " + i);
  x.end();
  x.begin("Current");
  const query = { action: "find", queries: ["paper needle"] };
  if (count > 20) await assert.rejects(x.context(query), /^Error: 21 matches; refine the query to at most 20 current nodes\.$/);
  else {
    const result = await x.context(query);
    assert.equal(result.matches.length, 20);
    assert.match(result.hint, /matches\[\]\.id are range IDs for fold\/replace start_id\/end_id, not read targets/);
    assert.equal(result.truncated, undefined);
  }
});

test("v13: frozen sessions keep summaries and archives but issue no notices or folds", async (t) => {
  const x = await summaries(t);
  x.notice(urgent);
  const c = x.controller(), id = "x" + String(x.sources[0].seq).padStart(6, "0");
  archive(x.engine, x.agent, "ingress:proof", "verbatim evidence");
  c.state.frozen = true;
  const before = [...x.session.surface.nodes];
  assert.equal(x.notice(urgent).messages.length, 0);
  assert.deepEqual([...x.session.surface.nodes], before);
  assert.equal((await x.context({ action: "read", target: "ingress:proof" })).lines[0].text, "verbatim evidence");
  const outer = outerCall(x);
  await assert.rejects(x.context({ action: "fold", changes: [{ start_id: id, text: null }] }, outer.exec), /frozen/);
  outer.finish();
  assert.ok(x.session.surface.nodes.includes(x.sources[0].seq));
});

test("v13: latest learns successful reads after results and excludes failed reads and writes", async (t) => {
  const x = await setup(t, { localCut: false });
  x.begin();
  x.notice();
  const c = x.controller();
  readRound(x, "failed", "read", { path: "same.txt" }, true);
  assert.equal(c.lastRead.size, 0);
  readRound(x, "write", "edit", { path: "same.txt" });
  assert.equal(c.lastRead.size, 0);
  readRound(x, "first", "read", { path: "same.txt" });
  const tau = c.policy.getReuseTau();
  readRound(x, "again-failed", "read", { path: "same.txt" }, true);
  assert.equal(c.policy.getReuseTau(), tau);
  readRound(x, "again", "shell", { command: "cat same.txt" });
  assert.ok(c.policy.getReuseTau() < tau);
  assert.deepEqual([...c.lastRead.keys()], ["same.txt"]);
  const q = c.policy.getOffloadPrior();
  c.pending.set("ingress:proof", c.steps);
  archive(x.engine, x.agent, "ingress:proof", "real archived proof");
  await assert.rejects(x.context({ action: "read", target: "ingress:proof#L999" }));
  assert.ok(c.pending.has("ingress:proof"));
  await x.context({ action: "read", target: "ingress:proof#L1" });
  assert.equal(c.pending.has("ingress:proof"), false);
  assert.ok(c.policy.getOffloadPrior() > q);
  assert.equal(c.lastRead.has("ingress:proof"), false);
});

test("v13: paper-v1 retains its unfiltered historical observation contract", async (t) => {
  const x = await setup(t, { penroPreset: "paper-v1", localCut: false });
  x.begin();
  x.notice();
  readRound(x, "paper-failed", "read", { path: "legacy.txt" }, true);
  assert.deepEqual([...x.controller().lastRead.keys()], ["legacy.txt"]);
});

test("v13: experimental correction appends after its result and preserves source bytes", async (t) => {
  const x = await summaries(t, { penroPreset: "experimental" });
  x.notice();
  const c = x.controller(), source = x.sources[0], id = "x" + String(source.seq).padStart(6, "0");
  assert.equal(c.grant, null, "correction does not need an economic grant");
  const outer = outerCall(x);
  emit(x, outer.event);
  const result = await x.context({ action: "replace", changes: [{ start_id: id, text: "The exact count is 7.", correction: true }] }, outer.exec);
  assert.equal(result.pending, true);
  assert.equal(view(x).filter((message) => message.source?.foldId).length, 0);
  outer.finish();
  const toolResult = x.session.snapshotEvents().findLast((event) => event.type === "tool/result");
  emit(x, toolResult);
  await c.correctionFlush;
  const current = view(x), correction = current.at(-1);
  assert.ok(textOf(correction).includes(`Correction to ${id}: The exact count is 7.`));
  assert.deepEqual(x.session.eventAt(source.seq).data, source.data);
  assert.ok(x.session.surface.nodes.includes(source.seq));
  assert.equal(x.session.eventAt(x.session.surface.nodes.at(-2)).type, "tool/result");
  assert.equal(c.state.foldCorrectionCount, 1);
  const saved = await persist(x);
  await saved.reopen();
});

for (const failed of [false, true]) test(`v13: PTC correction ${failed ? "cancels on inner error" : "retains the outer pair through reopen"}`, async (t) => {
  const x = await summaries(t, { penroPreset: "experimental" });
  x.notice();
  const c = x.controller(), id = "x" + String(x.sources[0].seq).padStart(6, "0");
  const outer = outerCall(x, { name: "run_code" }), innerId = outer.exec.callId + ":ptc:1";
  emit(x, outer.event);
  const args = { action: "replace", changes: [{ start_id: id, text: "PTC correction with exact facts.", correction: true }] };
  const data = { rootCallId: outer.exec.callId, subCallId: innerId, parentCallId: outer.exec.callId,
    name: "live_compact_context", arguments: args };
  x.append("tool/ptc-dispatch-start", data);
  await x.context(args, { callId: innerId, rootCallId: outer.exec.callId });
  x.append("tool/ptc-dispatch", { ...data, isError: failed, content: [{ type: "text", text: "settled" }] });
  outer.finish();
  const result = x.session.snapshotEvents().findLast((event) => event.type === "tool/result");
  emit(x, result);
  if (c.correctionFlush) await c.correctionFlush;
  const at = x.session.surface.nodes.indexOf(outer.event.seq);
  assert.equal(x.session.surface.nodes[at + 1], result.seq);
  assert.equal(view(x).filter((message) => message.source?.foldId).length, failed ? 0 : 1);
  assert.equal(c.pendingCorrection, undefined);
  const saved = await persist(x);
  await saved.reopen();
});

for (const reason of ["tool-error", "freeze", "preset", "stand-down", "abort", "stale-outer"])
  test(`v13: staged corrections cancel on ${reason}`, async (t) => {
    const x = await summaries(t, { penroPreset: "experimental" });
    x.notice();
    const c = x.controller(), source = x.sources[0], id = "x" + String(source.seq).padStart(6, "0");
    const outer = outerCall(x), cancellation = new AbortController();
    emit(x, outer.event);
    await x.context({ action: "fold", changes: [{ start_id: id, text: "Correction.", correction: true }] },
      { ...outer.exec, signal: cancellation.signal });
    if (reason === "freeze") c.state.frozen = true;
    if (reason === "preset") {
      c.state.preset = "latest";
      c.refreshPreset(x.agent);
    }
    if (reason === "stand-down") t.mock.method(x.engine, "standDown", () => true);
    if (reason === "abort") cancellation.abort();
    if (reason === "stale-outer") {
      outer.finish();
      const position = x.nextStep();
      x.append("step/start", position);
      const unrelated = x.append("assistant/message", { stream: [],
        ...position,
        message: createAssistantMessage({ source: x.agent.options, content: [{ type: "text", text: "different outer" }] }),
      }, { surfaceOp: "append" });
      emit(x, unrelated);
      x.append("step/end", position);
    }
    if (reason !== "stale-outer") outer.finish();
    const toolResult = x.session.snapshotEvents().findLast((event) => event.type === "tool/result");
    emit(x, reason === "tool-error" ? { ...toolResult, data: { ...toolResult.data,
      message: { ...toolResult.data.message, isError: true } } } : toolResult);
    assert.equal(c.pendingCorrection, undefined);
    assert.equal(view(x).filter((message) => message.source?.foldId).length, 0);
    assert.ok(x.session.surface.nodes.includes(source.seq));
  });

test("v13: override is experimental, one summary only and preserves all ordinary authorization", async (t) => {
  const x = await summaries(t, { penroPreset: "experimental" }, 2);
  x.notice(urgent);
  const c = x.controller(), id = [...c.grant.spans.keys()][0], outer = outerCall(x);
  const longer = sourceText("Expanded but explicitly corrected") + "more exact facts. ".repeat(400);
  const { folded } = await x.context({ action: "fold", changes: [{ start_id: id, text: longer, override: true }] }, outer.exec);
  outer.finish();
  assert.ok(textOf(view(x).find((message) => message.source?.foldId === folded[0].slice(5))).includes(longer.trim()));
  const baseline = await summaries(t, {}, 2);
  baseline.notice(urgent);
  const baselineId = [...baseline.controller().grant.spans.keys()][0], call = outerCall(baseline);
  await assert.rejects(baseline.context({ action: "fold", changes: [{ start_id: baselineId, text: "short", override: true }] }, call.exec), /Invalid fold change/);
  call.finish();
});
