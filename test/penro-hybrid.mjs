import assert from "node:assert/strict";
import test from "node:test";
import fs from "node:fs";
import { join } from "node:path";
import { createUserMessage, isAgentLoopRequest } from "@deepseek-ai/dsh-llm";
import { fidelityContract, POLICY_PRIORS } from "../penro-policy.js";
import Engine, { isCheckpoint } from "../index.js";
import { setup, persist, outerCall } from "./helpers/hybrid.mjs";
import { sessionDir, shadowDirectory } from "../shadow.js";

const block = (text) => ({ type: "text", text });
async function ingress(x, callId, text, name = "bash", extra = {}) {
  const exec = { agent: x.agent, name, arguments: { command: "pwd" }, callId, signal: x.signal, ...extra.exec };
  const result = { content: [block(text)], isError: false, ...extra.result };
  return await x.tools.ctx.waterfall("tools/post-execute", exec, result, async () => ({ kind: "accept" }));
}
const huge = "info ok\n".repeat(6300) + "Error: first diagnostic\n" + "tail stack\n".repeat(6500);

test("hybrid: separate engines admit one mid-turn maintenance per session step", async (t) => {
  const x = await setup(t);
  const otherScope = x.ctx.isolate("duplicate-maintenance");
  const other = new Engine(otherScope, { auto: false, retainTokens: 100 });
  await other.answeredRoute;
  other.engineFor = () => ({ engine: "cloud", source: "fixture" });
  x.engine.standDown = other.standDown = () => false;
  t.after(async () => otherScope.fiber.dispose());
  x.begin();
  let step = 0;
  while (x.meter.measure(x.session).totalTokens < 52000 && step < 48)
    x.round("concurrent" + step++);
  assert.ok(x.meter.measure(x.session).totalTokens >= 48000);
  x.agent.status = "running";
  x.agent.inbox = { nextStep: [], nextTurn: [] };
  let release;
  let entered;
  const started = new Promise((resolve) => { entered = resolve; });
  const blocked = new Promise((resolve) => { release = resolve; });
  const calls = [];
  x.engine.runDriverMaintenance = async (...args) => { calls.push("first"); entered(); await blocked; return true; };
  other.runDriverMaintenance = async () => { calls.push("other"); };
  const request = { agent: x.agent, signal: x.signal, turn: 1, step: step + 1, messages: [] };
  const revision = x.session.seq;
  const firstTask = x.engine.tryMidTurnCut(request, revision);
  try {
    await started;
    await other.tryMidTurnCut(request, revision);
    assert.deepEqual(calls, ["first"]);
  } finally {
    release();
    await firstTask;
  }
  await other.tryMidTurnCut(request, revision);
  assert.deepEqual(calls, ["first"], "a completed step cannot be scheduled twice");
  x.round("later-complete-step");
  await other.tryMidTurnCut({ ...request, step: step + 2 }, x.session.seq);
  assert.deepEqual(calls, ["first", "other"], "a later completed step remains eligible");
});

test("hybrid: ingress is reversible, session scoped, and fails open", async (t) => {
  const x = await setup(t);
  x.begin();
  const n = x.session.seq;
  assert.equal(x.tool().isConcurrencySafe({}), false);
  assert.equal((await ingress(x, "small", "OK")).content, undefined);
  for (const name of ["write", "edit", "todo_write", "subagent_run", "job_kill", "job_list", "live_compact_context", "str_replace_editor"])
    assert.equal((await ingress(x, "omit", huge, name)).content, undefined);
  const picture = { type: "image", data: "untouched" };
  const output = await ingress(x, "job", huge, "shell", {
    result: { content: [block(huge), picture], isError: true },
  });
  assert.ok(output.content, "expected preview");
  assert.equal(output.content[1], picture);
  assert.match(output.content[0].text, /first error @ line 6301/);
  assert.match(output.content[0].text, /\[shadow:ingress:job\]/);
  assert.equal(x.session.seq, n);
  const c = x.controller(),
    prior = c.policy.getOffloadPrior();
  const read = (target) => x.context({ action: "read", target });
  const page = await read("ingress:job#L6301-L6302");
  assert.equal(page.lines[0].text, "Error: first diagnostic");
  assert.ok(c.policy.getOffloadPrior() > prior);
  assert.equal(
    (await x.context({ action: "read", target: "ingress:job", query: "diagnostic" })).lines[0].line,
    6301,
  );
  for (const id of ["../job", "ingress:../job", "ingress:job/../x", "ingress:unregistered", "C:\\temp"])
    await assert.rejects(read(id));
  await assert.rejects(
    x.context({ action: "read", target: "ingress:job" }, { agent: { ...x.agent, session: { id: "other" } } }),
  );
  for (const [id, text, re] of [
    ["json", JSON.stringify({ data: huge }), /JSON object keys: data/],
    ["ndjson", '{"foo":"widget"}\n'.repeat(6000), /NDJSON .*keys: foo/],
  ]) {
    assert.match((await ingress(x, id, text)).content[0].text, re);
  }
  const root = shadowDirectory(),
    dir = sessionDir(root, x.session.id);
  const raw = fs
    .readdirSync(dir)
    .filter((s) => s.endsWith(".raw"))
    .map((s) => join(dir, s))
    .find((s) => fs.readFileSync(s, "utf8") === huge);
  assert.ok(raw);
  if (process.platform !== "win32") {
    assert.equal(fs.statSync(raw).mode & 0o777, 0o600);
    assert.equal(fs.statSync(dir).mode & 0o777, 0o700);
    fs.renameSync(raw, raw + ".orig");
    fs.symlinkSync(raw + ".orig", raw);
    await assert.rejects(read("ingress:job"));
  }
  fs.writeFileSync(join(x.root, "blocked"), "no directory");
  process.env.SPINE_SHADOW_DIR = join(x.root, "blocked");
  assert.equal((await ingress(x, "blocked", huge)).content, undefined);
  process.env.SPINE_SHADOW_DIR = root;
  assert.equal(x.engine.stateFor(x.agent).ingressOffloadCount, 3);
});

async function forkFixture(t, x, id, origin = "rewind", at = x.session.seq - 1) {
  const { buildForkCreation } = await import("@deepseek-ai/dsh-session-data");
  const fork = buildForkCreation(x.session, id, {
    at, meta: origin ? { origin, parentSession: x.session.id } : {},
  });
  const child = await setup(t, { localCut: false }, {
    header: fork.header, events: fork.options.seed, inheritedEventCount: fork.options.inheritedEventCount,
  }, shadowDirectory());
  const service = child.engine.hostService.bind(child.engine);
  const source = x.session;
  child.engine.hostService = (key) => {
    if (key === "sessions") return { get: (sid) => sid === source.id ? source : undefined, list: () => [source] };
    return service(key);
  };
  return child;
}

test("V4: inherited archives require the exact seeded event and stop at the fork boundary", async (t) => {
  const x = await setup(t);
  if (x.engine.answeredRoute == null) return t.skip("requires V4 fork data");
  x.begin();
  const id = "call_owned|fc_part";
  const preview = (await ingress(x, id, huge)).content[0].text;
  const seededResult = x.round(id, preview);
  x.round("ordinary", "exact visible result");
  x.end();
  x.capture();
  const boundary = x.session.seq - 1;
  x.begin();
  const later = (await ingress(x, "later", huge + "AFTER_BOUNDARY")).content[0].text;
  x.round("later", later);
  x.end();
  const child = await forkFixture(t, x, "rewind-owner", "rewind", boundary);
  const read = (target) => child.context({ action: "read", target });
  assert.equal((await read(`ingress:${id}#L6301`)).lines[0].text, "Error: first diagnostic");
  assert.equal((await read(id + "#L6301")).lines[0].text, "Error: first diagnostic");
  assert.equal((await read("ordinary")).lines[0].text, "exact visible result");
  child.begin("[shadow:ingress:later]");
  child.round("example", later);
  await assert.rejects(read("ingress:later"));
  await assert.rejects(read("later"));
  await assert.rejects(read(`ingress:${id}:catalog`));
  const plain = await forkFixture(t, x, "ordinary-fork", null, boundary);
  const page = await plain.context({ action: "read", target: `ingress:${id}#L6301` });
  assert.equal(page.lines[0].text, "Error: first diagnostic");
  const available = plain.engine.hostService.bind(plain.engine);
  plain.engine.hostService = (name) => name === "sessions" ? { list: () => [] } : available(name);
  await assert.rejects(plain.context({ action: "read", target: id }), /Inherited archive unavailable/);
  const service = child.engine.hostService.bind(child.engine);
  const storage = await persist(x);
  const reader = await storage.backend().open(x.session.id, "read");
  let restored;
  try { restored = (await reader.read()).events; } finally { await reader.close(); }
  const opens = [];
  child.engine.hostService = (name) => name === "sessions" ? { get: () => undefined } :
    name === "sessionData" ? { open: async (sid, options) => {
      opens.push([sid, options.mode]);
      return { header: x.session.header, inheritedEventCount: 0, seq: restored.length,
        readEvents: async (from, to) => restored.slice(from, to) };
    } } : service(name);
  assert.equal((await read(id + "#L6301")).lines[0].text, "Error: first diagnostic");
  assert.deepEqual(opens, [[x.session.id, "read"]]);
  child.engine.hostService = (name) => name === "sessions" ? { get: () => ({
    header: x.session.header, inheritedEventCount: 0,
    readEvents: async (from, to) => (await x.session.readEvents(from, to)).map((e) => ({ ...e, time: e.time + 1 })),
  }) } : service(name);
  await assert.rejects(read(id));
  child.engine.hostService = service;
  child.end();
  const grandchild = await forkFixture(t, child, "rewind-twice");
  const chain = new Map([[child.session.id, child.session], [x.session.id, x.session]]);
  grandchild.engine.hostService = (key) => key === "sessions" ? { get: (sid) => chain.get(sid) } : service(key);
  assert.equal((await grandchild.context({ action: "read", target: id + "#L6301" })).lines[0].text, "Error: first diagnostic");
  const subagent = await forkFixture(t, x, "subagent-copy", "subagent", boundary);
  await assert.rejects(subagent.context({ action: "read", target: id }), /Inherited archive unavailable/);
  const reused = await forkFixture(t, x, "fork-reused", "rewind", boundary);
  reused.begin();
  const local = reused.round(id, "A different child result");
  const bySeq = (seq) => reused.context({ action: "read", target: id + "#S" + seq + "#L1" });
  assert.equal((await bySeq(local.seq)).lines[0].text, "A different child result");
  assert.equal((await bySeq(seededResult.seq)).lines[0].text, "info ok");
  assert.equal((await read(id + "#S" + seededResult.seq + "#L6301")).lines[0].text, "Error: first diagnostic");
  await assert.rejects(bySeq(local.seq + 1));
  await assert.rejects(read("ingress:" + id + "#S" + seededResult.seq));
  await assert.rejects(read(id + "#S" + Number.MAX_SAFE_INTEGER + "0"));
  await assert.rejects(reused.context({ action: "read", target: id }), /Inherited archive unavailable/);
  const dir = sessionDir(shadowDirectory(), x.session.id);
  const file = fs.readdirSync(dir).find((s) => s.startsWith("ingress-") && s.endsWith(".raw") && fs.readFileSync(join(dir, s), "utf8") === huge);
  assert.ok(file);
  fs.appendFileSync(join(dir, file), "!");
  await assert.rejects(read(`ingress:${id}`), /Inherited archive unavailable/);
  fs.unlinkSync(join(dir, file.replace(/.raw$/, ".json")));
  await assert.rejects(read(id), /Inherited archive unavailable/);
});

test("V4: inherited folds and catalogs remain navigable after a child refold", async (t) => {
  const x = await setup(t, { localCut: false });
  if (x.engine.answeredRoute == null) return t.skip("requires V4 fork data");
  x.begin();
  for (let i = 0; i < 12; i++) x.round("work" + i, "seed evidence " + i + "\n" + "ok evidence\n".repeat(1700));
  x.end();
  x.begin("next phase");
  for (let i = 0; i < 3; i++) x.round("tail" + i, "protected");
  x.notice({ contextWindow: 40000 });
  const { matches } = await x.context({ action: "find", queries: ["seed evidence"] });
  const outer = outerCall(x);
  const { folded } = await x.context({ action: "fold", changes: [
    { start_id: matches[0].id, end_id: matches[5].id, text: "Decision A. " + "evidence ".repeat(650) },
    { start_id: matches[6].id, end_id: matches[11].id, text: "Decision B. " + "details ".repeat(650) },
  ] }, outer.exec);
  outer.finish();
  x.end();
  const child = await forkFixture(t, x, "child-stage", "side");
  const read = (target) => child.context({ action: "read", target });
  assert.ok((await read("fold:index")).lines.some((line) => line.text.endsWith(folded[0] + ":catalog")));
  for (const target of [folded[0], folded[0] + ":catalog"])
    assert.deepEqual(await read(target), await x.context({ action: "read", target }));
  child.begin("continue");
  for (let i = 0; i < 3; i++) child.round("new" + i, "protected");
  child.notice({ contextWindow: 1500 });
  const { matches: [a, b] } = await child.context({ action: "find", queries: ["Decision A", "Decision B"] });
  const next = outerCall(child);
  const nested = await child.context({ action: "replace", changes: [
    { start_id: a.id, end_id: b.id, text: "Combined decisions." },
  ] }, next.exec);
  next.finish();
  assert.ok((await read(nested.folded[0] + ":catalog")).lines.some((l) => l.text.endsWith(folded[0] + ":catalog")));
  assert.deepEqual(await read(folded[1]), await x.context({ action: "read", target: folded[1] }));
  await assert.rejects(x.context({ action: "read", target: nested.folded[0] }));
});

test("hybrid: Responses call IDs survive ingress, local cut pointers and fold catalogs", async (t) => {
  const x = await setup(t);
  x.begin();
  const id = "call_example|fc_first";
  const pointer = `[shadow:ingress:${id}]`;
  const read = (target) => x.context({ action: "read", target });
  for (const bad of ["|fc_first", "call_example|", "call_a|fc_b|extra", "call_a|fc_..", "a|" + "b".repeat(239)])
    assert.equal((await ingress(x, bad, huge)).content, undefined);
  for (const callId of ["plain", id, "call_example|fc_second"]) {
    const text = huge.replace("first diagnostic", callId);
    const output = await ingress(x, callId, text, "run_code");
    assert.ok(output.content, `missing preview for ${callId}`);
    const preview = output.content[0].text;
    assert.ok(preview.includes(`[shadow:ingress:${callId}]`));
    await assert.rejects(read(callId));
    x.round(callId, preview, "run_code");
    for (const target of [callId, "ingress:" + callId])
      assert.equal((await read(target + "#L6301")).lines[0].text, "Error: " + callId);
  }
  const { checkpointPointers } = await import("../plan.js");
  const message = { toolCallId: id, content: [block(pointer + " [shadow:ingress:other|fc_second]")] };
  assert.equal(checkpointPointers("cut1", [message]).text, "[shadow:cut:cut1]\n" + pointer);
  x.round("evidence", "PTC evidence\n".repeat(8000));
  x.end();
  x.begin("next phase");
  x.notice({ contextWindow: 12000 });
  const ids = [...x.controller().grant.spans.keys()];
  const outer = outerCall(x);
  const { folded } = await x.context({ action: "fold",
    changes: [{ start_id: ids[0], end_id: ids.at(-1), text: "Completed stage." }] }, outer.exec);
  outer.finish();
  assert.ok((await read(folded[0] + ":catalog")).lines.some((row) => row.text === "- " + pointer));
  assert.equal((await read(id + "#L6301")).lines[0].text, "Error: " + id);
});

function observeUsage(x, usage) {
  x.controller().observe({ type: "assistant/message", data: { usage } }, x.session);
}

test("hybrid: count prompt and cached input, reserve output only in the policy window", async (t) => {
  const x = await setup(t);
  x.begin();
  x.notice();
  const c = x.controller();
  observeUsage(x, {
    inputTokens: 101,
    cacheReadTokens: 37,
    cacheWriteTokens: 19,
    outputTokens: 200,
    totalTokens: 357,
  });
  assert.equal(c.latest, 157);
  assert.equal(c.latestSurfaceGen, x.session.surface.contentGeneration);
  observeUsage(x, { totalTokens: 500, outputTokens: 375 });
  assert.equal(c.latest, 125);
  observeUsage(x, { totalTokens: 5, outputTokens: 9 });
  assert.equal(c.latest, 125, "invalid usage must not replace a valid provider baseline");
  for (const [window, maxTokens, reserved] of [
    [80000, 4096, 4096],
    [80000, 40000, 12000],
    [80000, Infinity, 12000],
    [80001, -1, 12000],
    [200000, undefined, 16384],
    [80000, 0, 12000],
  ]) {
    const agent = { session: { requestHeader: () => ({ config: { ...x.agent.options, maxTokens } }) } };
    c.configure(agent, { contextWindow: window });
    assert.equal(c.contextWindow, window);
    assert.equal(c.policy.cfg.usableWindow, window - reserved);
  }
});

test("hybrid: appended input drives fold pressure without replacing the usage anchor", async (t) => {
  const x = await setup(t);
  x.begin();
  x.notice();
  x.round("earlier", "earlier work\n".repeat(3800));
  for (let n = 0; n < 4; n++) x.round("tail" + n, "ok");
  observeUsage(x, { inputTokens: 60000 });
  const generation = x.session.surface.contentGeneration;
  x.end();
  x.begin("new instructions\n".repeat(36000));
  assert.equal(x.session.surface.contentGeneration, generation);
  const measured = x.meter.measure(x.session).totalTokens;
  assert.ok(measured > 100000);
  const text = x.notice({ contextWindow: 116384 }).messages.at(-1)?.content[0].text;
  assert.match(text ?? "", /Low headroom .~0K before limit/);
  assert.equal(x.controller().latest, 60000);
});

test("hybrid: refuse an unreadable local cut before rotating or replacing anything", async (t) => {
  const x = await setup(t);
  const root = shadowDirectory();
  const dir = sessionDir(root, x.session.id);
  x.begin();
  for (let n = 0; n < 14; n++) x.round("local" + n);
  x.end();
  x.capture();
  const before = [...x.session.surface.nodes];
  const cap = process.env.SPINE_SHADOW_MAX_BYTES;
  t.after(() => {
    if (cap == null) delete process.env.SPINE_SHADOW_MAX_BYTES;
    else process.env.SPINE_SHADOW_MAX_BYTES = cap;
  });
  process.env.SPINE_SHADOW_MAX_BYTES = "4096";
  await x.engine.finishTurn(x.agent, x.session.snapshotEvents(), { skipCapture: true });
  assert.deepEqual([...x.session.surface.nodes], before);
  assert.deepEqual(fs.readdirSync(dir).filter((name) => name.startsWith("cut-")), []);
});

test("hybrid: repeated call IDs require a matching result sequence", async (t) => {
  const x = await setup(t);
  x.begin();
  const large = "ONLY_A\n" + huge;
  const preview = (await ingress(x, "same", large)).content[0].text;
  const a = x.round("same", preview);
  const b = x.round("same", "ONLY_B\n第二行");
  const echo = x.round("same", preview);
  x.round("other", "NOT_THE_SAME");
  const composite = "call_repeat|fc_item";
  x.round(composite, "first");
  const second = x.round(composite, "second");
  x.end();
  const read = (target) => x.context({ action: "read", target });
  await assert.rejects(read("same"), new RegExp(`same#S${a.seq}.*same#S${b.seq}`));
  assert.equal((await read(`same#S${a.seq}#L6302`)).lines[0].text, "Error: first diagnostic");
  assert.equal((await read(`same#S${b.seq}`)).lines[0].text, "ONLY_B");
  assert.equal((await read(`same#S${b.seq}#L2`)).lines[0].text, "第二行");
  assert.equal((await read(`same#S${echo.seq}`)).totalLines, preview.split("\n").length);
  assert.equal((await read("ingress:same")).lines[0].text, "ONLY_A");
  await assert.rejects(read(`same#S${b.seq + 1}`));
  await assert.rejects(read(`other#S${a.seq}`));
  await assert.rejects(read(`ingress:same#S${b.seq}`));
  await assert.rejects(read(composite), /Ambiguous tool call ID/);
  assert.equal((await read(`${composite}#S${second.seq}`)).lines[0].text, "second");
  await assert.rejects(read(`${composite}|extra#S${second.seq}`));
  if (x.engine.answeredRoute != null) await (await persist(x)).reopen();
});

test("hybrid: a second large same-ID result stays inline and is read by its own sequence (#114 BUG-10)", async (t) => {
  const { offload } = await import("../penro-ingress.js");
  const x = await setup(t);
  x.begin();
  const first = await ingress(x, "same", "FIRST\n" + huge);
  const a = x.round("same", first.content[0].text);
  const second = "SECOND\n" + huge.replace("first diagnostic", "second diagnostic");
  const exec = { agent: x.agent, name: "bash", callId: "same", arguments: {}, signal: x.signal };
  assert.equal(offload(x.engine, exec, { content: [block(second)] }, x.controller(), { ingressOffload: true }), undefined);
  assert.equal((await ingress(x, "same", second)).content, undefined);
  const b = x.round("same", second);
  x.end();
  const read = (target) => x.context({ action: "read", target });
  await assert.rejects(read("same"), new RegExp(`same#S${a.seq}.*same#S${b.seq}`));
  assert.equal((await read(`same#S${a.seq}#L6302`)).lines[0].text, "Error: first diagnostic");
  assert.equal((await read(`same#S${b.seq}#L6302`)).lines[0].text, "Error: second diagnostic");
  assert.equal((await read("ingress:same")).lines[0].text, "FIRST");
  assert.equal(x.engine.stateFor(x.agent).ingressOffloadCount, 1);
});

function assertInvalidated(x) {
  const c = x.controller();
  assert.equal(c.grant, null);
  assert.equal(c.latest, 0);
  assert.equal(c.requestSeq, -1);
  const measured = x.meter.measure(x.session).totalTokens;
  const decide = c.policy.decide.bind(c.policy);
  let seen;
  c.policy.decide = (groups, tokens) => {
    seen = tokens;
    return decide(groups, tokens);
  };
  try {
    c.notice(x.agent);
    assert.equal(seen, measured);
    // A projected or replayed surface may bypass session/event, even at the same seq.
    c.latest = measured + 999;
    c.latestSurfaceGen = x.session.surface.contentGeneration - 1;
    c.requestGeneration = c.latestSurfaceGen;
    seen = undefined;
    c.notice(x.agent);
    assert.equal(seen, measured);
    assert.equal(c.latest, 0);
  } finally {
    c.policy.decide = decide;
  }
}

for (const mode of ["hybrid", "pure"]) test(`${mode}: official pressure replacement invalidates usage and fold authorization`, async (t) => {
  const x = await setup(t, { auto: true, ...(mode === "pure" && { localCut: false }) });
  x.begin();
  x.round("large", "evidence example\n".repeat(57000));
  for (let n = 0; n < 4; n++) x.round("small" + n, "ok");
  x.end();
  x.begin("continue");
  x.notice({ contextWindow: 80000 });
  assert.ok(x.controller().grant);
  observeUsage(x, { inputTokens: 275000 });
  const c = x.controller(), p = c.policy;
  p.rentActive = p.rentDone = p.rentSummary = p.rentMixed = 777;
  p.est.prevLatest = c.latest;
  x.llm.stream = async function* () {
    yield { type: "text-delta", index: 0, text: "Summary of completed task." };
    yield { type: "finish", reason: { kind: "stop" } };
  };
  const e = x.engine;
  e.listedProviders = () => [{ id: "fixture", visibleModels: ["gpt-5.4"], baseURL: "https://offline.invalid" }];
  e.providerLayers = e.configurableProviders = e.catalogProviders = () => [];
  e.profilePatchText = () => "";
  assert.ok(await e.compactIfNeeded(x.agent, "pressure", x.signal));
  assert.equal(c.state.nativeCompactions, 1);
  assert.equal(c.latestFromUsage, false);
  assert.equal(p.est.prevLatest, undefined);
  assert.equal(p.justCompacted, true);
  assert.deepEqual([p.rentDone, p.rentActive, p.rentSummary, p.rentMixed], [0, 0, 0, 0]);
  assertInvalidated(x);
  if (mode === "pure") {
    const events = x.session.snapshotEvents();
    assert.equal(events.filter(e => e.data.source?.kind === "spine-checkpoint").length, 0);
    const start = events.findIndex(e => e.type === "compaction/start");
    assert.ok(start >= 0);
    assert.equal(events[start + 1].type, "compaction/summary");
    assert.equal(events[start + 2].surfaceOp.op, "replace");
    assert.equal(events[start + 3].type, "compaction/end");
    x.round("after-pressure", "still working");
    x.end();
    if (e.answeredRoute != null) await (await persist(x)).reopen();
  }
});

test("local cuts: only repeat settled jobs touching this cut, even within a turn", async () => {
  const { buildCard, collectJobs } = await import("../plan.js");
  const events = [
    { seq: 1, type: "turn/start", data: { turn: 3 } },
    { seq: 3, type: "job/registered", data: { jobId: "bash-first", toolCall: { callId: "first:ptc:1" } } },
    { seq: 4, type: "job/settled", data: { jobId: "bash-first", status: "completed" } },
    { seq: 5, type: "job/registered", data: { jobId: "bash-across", toolCall: { callId: "first:ptc:2" } } },
    { seq: 6, type: "job/registered", data: { jobId: "bash-open", toolCall: { callId: "first:ptc:3" } } },
    { seq: 12, type: "job/settled", data: { jobId: "bash-across", status: "failed" } },
    { seq: 13, type: "job/registered", data: { jobId: "bash-second", toolCall: { callId: "second" } } },
    { seq: 14, type: "job/settled", data: { jobId: "bash-second", status: "completed" } },
  ];
  const cardAt = (callSeq, seq, toolCallId, records = events) => buildCard("", "", [
    { role: "tool", turn: 3, seq, callSeq, toolCallId, text: "finished" },
  ], { jobs: collectJobs(records), midTurn: true }).text;
  const firstCard = cardAt(2, 8, "first");
  const secondCard = cardAt(11, 15, "second");
  assert.match(firstCard, /bash-first/);
  assert.doesNotMatch(firstCard, /bash-second/);
  assert.doesNotMatch(secondCard, /bash-first/);
  assert.match(secondCard, /bash-second/);
  for (const card of [firstCard, secondCard]) {
    assert.match(card, /bash-open/);
    assert.match(card, /bash-across.*failed/);
  }
  assert.doesNotMatch(cardAt(20, 25, "third"), /bash-(first|across|second)/);
  assert.match(cardAt(20, 25, "third", events.map(({ type, data }) => ({ type, data }))), /bash-first/);
  const killed = collectJobs([
    { seq: 2, type: "tool/result", data: { turn: 3, message: { toolCallId: "a", content: "started background job bash-fallback" } } },
    { seq: 4, type: "tool/call", data: { turn: 3, callId: "b", name: "job_kill", arguments: '{"job_id":"bash-fallback"}' } },
    { seq: 5, type: "tool/result", data: { turn: 3, message: { toolCallId: "b", content: "killed" } } },
  ]);
  assert.equal(killed[0].endSeq, 5);
  assert.equal(killed[0].startSeq, 2);
});

test("hybrid: schedule low-gain turn-end batches (#133)", async (t) => {
  async function run(t, {
    floor = 2000, window = 256000, growth = 0, route = "fixture", config = {}, shortTail = false,
    work = (x) => x.round("small", "ok\n".repeat(1500)), pending = false,
  } = {}) {
    const x = await setup(t, { turnEndMinGain: floor, ...config });
    x.agent.options.maxTokens = 8192;
    x.begin("prior context\n".repeat(shortTail ? 16000 : 11000));
    work(x);
    for (let i = 0; i < 3; i++) x.round("recent" + i, shortTail ? "ok" : "recent data\n".repeat(6500));
    x.end();
    x.capture();
    if (pending === "event") x.append("model/selection", { provider: route, model: "new-model" });
    else if (pending) x.agent.model = { current: () => ({ provider: route, model: "new-model" }) };
    x.session.requestContext = () => ({ ...x.agent.options, provider: route, contextWindow: window });
    const state = x.engine.stateFor(x.agent);
    state.turnBase = x.meter.measure(x.session).totalTokens - growth;
    const before = [...x.session.surface.nodes];
    const save = t.mock.method(x.engine, "saveShadowBodyAsync");
    const done = await x.engine.finishTurn(x.agent, x.session.snapshotEvents(), { skipCapture: true });
    assert.equal(done, true);
    const rows = fs.readFileSync(join(shadowDirectory(), "spine-decisions.jsonl"), "utf8").trim().split("\n").map(JSON.parse);
    return { x, state, before, rows, writes: save.mock.callCount(), cuts: rows.filter((r) => r.result === "committed") };
  }

  await t.test("default path: a legal but expensive small cut still commits", async (t) => {
    const { state, cuts, writes } = await run(t, { floor: 0 });
    assert.equal(cuts.length, 1);
    assert.equal(state.localCutCount, cuts.length);
    assert.equal(state.cutSavedTokens, cuts[0].saved);
    assert.equal(writes, 1);
    assert.ok(cuts[0].tokens >= 1000 && cuts[0].saved > 0 && cuts[0].saved < 2000);
  });
  await t.test("room to wait: keep the original without a cut backup or a retry", async (t) => {
    const { x, state, before, rows, writes, cuts } = await run(t);
    assert.equal(writes, 0);
    assert.equal(cuts.length, 0);
    assert.equal(state.approvedCard, null);
    assert.deepEqual([...x.session.surface.nodes], before);
    assert.ok(!fs.existsSync(join(shadowDirectory(), "spine-cuts.jsonl")));
    const skip = rows.find((r) => r.trigger === "turn-end" && r.reason === "turn-end-low-gain");
    assert.equal(skip.phase, "cut-skip");
    assert.ok(skip.estimatedSaved > 0 && skip.estimatedSaved < 2000);
    assert.ok(skip.estimatedRewrite > skip.estimatedSaved);
  });
  await t.test("a second span can amortize the same suffix", async (t) => {
    const { cuts } = await run(t, { work(x) {
      x.round("small", "ok\n".repeat(1500));
      x.round("more", "large log line\n".repeat(9000));
    } });
    assert.equal(cuts.length, 2);
    assert.ok(cuts[0].saved < 2000 && cuts[1].saved > 2000);
  });
  const smallPair = {
    config: { chunkMax: 1300 },
    work(x) {
      x.round("one", "ok\n".repeat(1500));
      x.round("two", "ok\n".repeat(1500));
    },
  };
  await t.test("price both small windows once before opening a drain", async (t) => {
    const { rows, writes, before, x } = await run(t, { ...smallPair, floor: 2100 });
    const skip = rows.find((row) => row.reason === "turn-end-low-gain");
    assert.equal(writes, 0);
    assert.deepEqual([...x.session.surface.nodes], before);
    assert.equal(skip.plannedCuts, 2);
    assert.ok(skip.estimatedSaved > skip.tokens && skip.estimatedSaved < 2100);
    assert.ok(skip.estimatedRewrite > 50000 && skip.estimatedRewrite < 65000);
  });
  await t.test("a qualifying batch is not vetoed again on its last cut", async (t) => {
    const { cuts, writes } = await run(t, { ...smallPair, floor: 1500 });
    assert.equal(writes, 2);
    assert.equal(cuts.length, 2);
    assert.ok(cuts.every((row) => row.saved < 1500));
    assert.ok(cuts[0].saved + cuts[1].saved >= 1500);
  });
  await t.test("partial packing keeps the stock drain instead of double counting a split window", async (t) => {
    const { cuts } = await run(t, {
      floor: 6000, config: { chunkMax: 3300 },
      work(x) {
        for (let i = 0; i < 5; i++) x.round("pack" + i, "ok\n".repeat(1450));
      },
    });
    assert.equal(cuts.length, 3);
    assert.equal(cuts[0].tokens, cuts[1].tokens);
    assert.ok(cuts[0].tokens > cuts[2].tokens);
  });
  const alternatives = {
    shortTail: true,
    work(x) {
      x.round("old", "other\n".repeat(3200));
      x.round("long", "long log line\n".repeat(3700), "read");
    },
  };
  async function checkOpening(t, floor, stop, retainOld) {
    const { x, cuts } = await run(t, { ...alternatives, floor, config: { keepRoundTokens: stop } });
    assert.equal(cuts.length, 1);
    assert.ok(cuts[0].after <= stop);
    const visible = x.session.surface.nodes.map((n) => x.session.eventAt(n).data.message?.toolCallId);
    assert.equal(visible.includes("old"), retainOld);
    assert.ok(!visible.includes("long"));
    assert.ok(visible.includes("recent2"));
    return cuts[0].after;
  }
  await t.test("preserve more prefix if both legal candidates reach the stop line", async (t) => {
    await checkOpening(t, 2000, 62000, true);
  });
  await t.test("charge the read pointer at the stop boundary", async (t) => {
    // Measure the actual card; marker and pointer lengths vary across releases.
    const afterRead = await checkOpening(t, 2000, 62000, true);
    await checkOpening(t, 2000, afterRead - 1, false);
  });
  await t.test("do not fence off older work if the long read alone falls short", async (t) => {
    await checkOpening(t, 2000, 60000, false);
  });
  await t.test("leave the original ranking alone when disabled", async (t) => {
    await checkOpening(t, 0, 62000, false);
  });
  for (const [name, options] of [
    ["pending model selection before request header changes", { pending: true }],
    ["headless selection without an agent model reader", { pending: "event" }],
    ["near pressure", { window: 160000 }],
    ["route pressure override", { config: {
      modelPolicies: [{ provider: "fixture", model: "gpt-5.4", thresholdRatio: 0.35 }],
    } }],
    ["projected pressure", { growth: 90000 }],
    ["unknown window", { window: null }],
    ["changed route", { route: "different" }],
    ["sufficient gain", { floor: 100 }],
    ["small gain covers a short suffix", { shortTail: true }],
  ]) await t.test(name, async (t) => {
    assert.equal((await run(t, options)).cuts.length, 1);
  });
});

test("hybrid: local cut references the exact archive and raw call", async (t) => {
  const x = await setup(t);
  x.begin();
  const preview = (await ingress(x, "huge", huge)).content[0].text;
  const bare = (target) => x.context({ action: "read", target });
  await assert.rejects(bare("huge"));
  for (let n = 0; n < 7; n++) x.round("local" + n);
  const original = x.round("huge", preview);
  for (let n = 7; n < 14; n++) x.round("local" + n);
  x.end();
  x.capture();
  observeUsage(x, { inputTokens: 97000 });
  x.notice({ contextWindow: 20000 });
  const c = x.controller(), p = c.policy, est = p.est;
  assert.ok(c.grant);
  assert.equal(est.prevLatest, 97000);
  const before = x.meter.measure(x.session).totalTokens;
  const unchanged = () => [est.ewmaCompactOut, est.ewmaSummaryRatio, est.ewmaFoldRatio, est.doneCompactions,
    p.rentDone, p.rentSummary, p.rentMixed, p.justCompacted, ...est.deltas];
  p.rentActive = 1000;
  p.rentDone = 800;
  p.rentSummary = 600;
  p.rentMixed = 500;
  const prior = unchanged();
  const hook = c.onLocalPrune.bind(c);
  let expectedActive = p.rentActive;
  c.onLocalPrune = (info, session) => {
    hook(info, session);
    const remaining = x.meter.measure(session).nodes
      .filter(({ seq }) => ["assistant/message", "tool/result"].includes(session.eventAt(seq).type))
      .reduce((sum, n) => sum + n.tokens, 0);
    expectedActive *= remaining / (remaining + info.removedTokens);
  };
  await x.engine.finishTurn(x.agent, x.session.snapshotEvents(), { skipCapture: true });
  const card = x.session.snapshotEvents().find((e) => e.data.source?.kind === "spine-checkpoint");
  assert.ok(card);
  const rendered = card.data.content.map((part) => part.text).join("");
  assert.ok(card.data.content[0].text.endsWith("\n\nSpine extract."));
  assert.ok(!rendered.includes("Spine extract.Spine extract."));
  const delta = x.meter.measure(x.session).totalTokens - before;
  assert.ok(delta < 0);
  assert.equal(c.latest, 97000 + delta);
  assert.equal(c.latestFromUsage, true);
  assert.equal(c.latestSurfaceGen, x.session.surface.contentGeneration);
  assert.equal(est.prevLatest, c.latest);
  assert.equal(c.requestSeq, -1);
  assert.equal(c.grant, null);
  assert.deepEqual(unchanged(), prior);
  assert.ok(expectedActive > 0 && expectedActive < 1000);
  assert.equal(p.rentActive, expectedActive);
  assert.ok(!x.session.surface.nodes.includes(original.seq));
  const priorQ = p.getOffloadPrior(), misses = est.archiveMisses;
  const page = await bare("huge#L4200-L4201");
  assert.equal(page.totalLines, huge.split("\n").length);
  assert.deepEqual(page.lines.map((r) => r.text), huge.split("\n").slice(4199, 4201));
  assert.ok(p.getOffloadPrior() > priorQ);
  assert.equal(est.archiveMisses, misses);
  const target = "cut:" + card.data.source.compactionId;
  assert.ok(card.data.content.some((b) => b.text.includes("[shadow:" + target + "]")));
  assert.ok((await x.context({ action: "read", target })).totalLines > 1);
  const id = card.sourceEventSeqs
    .map((n) => x.session.eventAt(n))
    .find((e) => e.type === "tool/result" && e.data.message.toolCallId.startsWith("local")).data
    .message.toolCallId;
  assert.equal((await x.context({ action: "read", target: id })).lines[0].text, "INFO healthy response");
  if (x.engine.answeredRoute != null) {
    const child = await forkFixture(t, x, "inherited-cut");
    const args = { action: "read", target, offset: 2, limit: 5 };
    assert.deepEqual(await child.context(args), await x.context(args));
    assert.equal((await child.context({ action: "read", target: "huge#L6301" })).lines[0].text, "Error: first diagnostic");
  }
});

test("a rewind can refold inherited summaries without opening parent archives", async (t) => {
  const x = await setup(t, { localCut: false });
  if (x.engine.answeredRoute == null) return t.skip("requires a V4 session-data host");
  const { buildForkCreation } = await import("@deepseek-ai/dsh-session-data");
  x.begin();
  for (let i = 0; i < 12; i++) x.round("work" + i, "seed evidence " + i + "\n" + "ok evidence\n".repeat(1700));
  x.end();
  x.begin("next phase");
  for (let i = 0; i < 3; i++) x.round("tail" + i, "protected");
  x.notice({ contextWindow: 40000 });
  const { matches } = await x.context({ action: "find", queries: ["seed evidence"] });
  const outer = outerCall(x);
  const { folded } = await x.context({ action: "fold", changes: [
    { start_id: matches[0].id, end_id: matches[5].id, text: "Decision: keep CSV. " + "evidence ".repeat(650) },
    { start_id: matches[6].id, end_id: matches[11].id, text: "Decision: use UTC. " + "details ".repeat(650) },
  ] }, outer.exec);
  outer.finish();
  const preview = (await ingress(x, "archived", huge)).content[0].text;
  x.round("archived", preview);
  x.end();
  const fork = buildForkCreation(x.session, "rewind-test", {
    at: x.session.seq - 1, meta: { origin: "rewind", parentSession: x.session.id },
  });
  const child = await setup(t, { localCut: false }, {
    header: fork.header, events: fork.options.seed, inheritedEventCount: fork.options.inheritedEventCount,
  }, shadowDirectory());
  child.begin("continue");
  for (let i = 0; i < 3; i++) child.round("new" + i, "protected");
  child.notice({ contextWindow: 1500 });
  const read = (target) => child.context({ action: "read", target });
  await assert.rejects(read(folded[0]), /Inherited.*summary/);
  await assert.rejects(read("ingress:archived"), /Inherited.*preview/);
  const { matches: [a, b] } = await child.context({ action: "find", queries: ["Decision: keep", "Decision: use"] });
  const next = outerCall(child);
  const result = await child.context({ action: "replace", changes: [
    { start_id: a.id, end_id: b.id, text: "Phase complete." },
  ] }, next.exec);
  next.finish();
  const catalog = await read(result.folded[0] + ":catalog");
  const pointers = catalog.lines.filter((l) => l.text.includes("Inherited summary only"));
  assert.equal(pointers.length, 2);
  const prior = await read(pointers[0].text.split(" → ").at(-1));
  assert.ok(prior.lines.some((l) => l.text.includes("Decision: keep CSV")));
  assert.ok(!prior.lines.some((l) => l.text.includes("Decision: use UTC")));
  assert.ok(!prior.lines.some((l) => l.text === "ok evidence"));
  child.end();
  const reopened = await setup(t, { localCut: false }, {
    header: child.session.header, events: [...child.session.snapshotEvents()],
    inheritedEventCount: child.session.inheritedEventCount,
  }, shadowDirectory());
  assert.deepEqual(await reopened.context({ action: "read", target: prior.target }), prior);
});

function assertTiming(x, folds) {
  const events = x.session.snapshotEvents();
  const decisions = fs
    .readFileSync(join(shadowDirectory(), "spine-decisions.jsonl"), "utf8")
    .trim()
    .split("\n")
    .map((s) => JSON.parse(s));
  const committed = decisions.filter((d) => d.phase === "cut" && d.result === "committed");
  const starts = events.filter((e) => e.type === "compaction/start");
  const ends = events.filter((e) => e.type === "compaction/end");
  const cards = (kind) => events.filter((e) => e.type === "user/message" && e.data.source?.kind === kind);
  assert.equal(cards("spine-fold").length, folds);
  assert.equal(decisions.filter((d) => d.kind === "stage-fold").length, folds);
  assert.equal(starts.length, committed.length);
  assert.equal(ends.length, committed.length);
  assert.equal(cards("spine-checkpoint").length, committed.length);
  for (const [i, start] of starts.entries()) {
    const card = cards("spine-checkpoint")[i];
    assert.ok(start.seq < card.seq && card.seq < ends[i].seq);
    assert.equal(start.data.compactionId, ends[i].data.compactionId);
    assert.equal(start.data.compactionId, card.data.source.compactionId);
  }
  for (const card of cards("spine-fold")) {
    const price = x.session.eventAt(card.seq - 1);
    assert.equal(price.type, "compaction/prune");
    const { start, end } = price.data.shadowedRange;
    assert.deepEqual(card.surfaceOp, { op: "replace", startSeq: start, endSeq: end });
    assert.deepEqual(card.sourceEventSeqs, [price.seq, ...price.data.shadowedSeqs]);
    assert.ok(card.data.source.foldId);
    assert.equal(card.data.source.foldId, card.data.source.compactionId);
  }
  return committed.length;
}

test("hybrid: context tool explains find range IDs versus read targets", async (t) => {
  const x = await setup(t);
  x.begin();
  x.round("lookup", "unique searchable evidence");
  x.end();
  x.begin("Current");
  const tool = x.tool();
  assert.match(tool.description, /x\*\/r\* range IDs.*NOT valid read targets/);
  assert.match(tool.parameters.properties.target.description, /NOT read targets/);
  assert.match(tool.parameters.properties.queries.description, /not read targets/);
  assert.match(tool.parameters.properties.changes.description, /start_id\/end_id/);
  const result = await x.context({ action: "find", queries: ["unique searchable evidence"] });
  assert.equal(result.matches.length, 1);
  assert.match(result.hint, /range IDs for fold\/replace start_id\/end_id, not read targets/);
  await assert.rejects(
    x.context({ action: "read", target: result.matches[0].id }),
    /is a find range ID, not a read target/,
  );
  await assert.rejects(
    x.context({ action: "read", target: "fold:not-a-uuid" }),
    /Invalid fold archive ID/,
  );
});

test("hybrid: single group fold, checkpoint floor and separate lifecycle accounting", async (t) => {
  const x = await setup(t);
  x.begin();
  const tool = x.tool();
  assert.deepEqual(tool.parameters.properties.changes.items.required, ["start_id", "text"]);
  assert.match(tool.description, /ONLY when a <live_compact_notice> is present/);
  x.notice();
  x.round("solo", "solo evidence\n".repeat(20000));
  x.end();
  x.begin("continue");
  for (let i = 0; i < 3; i++) x.round("tail" + i, "ok");
  const c = x.controller();
  const before = x.meter.measure(x.session).totalTokens;
  observeUsage(x, { inputTokens: before + 9000, outputTokens: 1500 });
  const req = x.notice({ contextWindow: 30000 });
  const {
    matches: [{ id }],
  } = await x.context({ action: "find", queries: ["solo evidence"] });
  const text = req.messages.at(-1).content[0].text;
  assert.ok(text.includes(id + " ("));
  assert.match(text, /tokens, work: shell pwd/);
  assert.match(text, /Low headroom .*Fold now/);
  assert.ok(!text.includes(id + ".." + id));
  const args = { action: "fold", changes: [{ start_id: id, text: "Single stage complete." }] };
  const outer = outerCall(x);
  const n = x.session.seq;
  const activeTokens = x.meter.measure(x.session).totalTokens - before;
  const result = await x.context(args, { callId: outer.exec.callId });
  assert.equal(c.lastOutputTokens, undefined);
  assert.equal(c.policy.est.ewmaCompactOut, 1150);
  assert.equal(c.latest, x.meter.measure(x.session).totalTokens + 9000 - activeTokens);
  assert.equal(c.policy.est.prevLatest, c.latest);
  assert.equal(c.latestSurfaceGen, x.session.surface.contentGeneration);
  assert.equal(c.grant, null);
  assert.equal(c.requestSeq, -1);
  assert.equal(x.session.seq, n + 2);
  const card = x.session.eventAt(n + 1);
  assert.equal(result.folded[0], "fold:" + card.data.source.foldId);
  assert.ok(isCheckpoint(x.session, card.seq));
  outer.finish();
  const retry = outerCall(x);
  await assert.rejects(x.context(args, retry.exec), /No current fold notice/);
  retry.finish();
  await assert.rejects(
    x.engine.commitSelectedSpan(
      x.agent,
      {
        start: card.seq,
        end: card.seq,
        card: { ok: true, text: "do not overwrite" },
      },
      x.signal,
    ),
    /checkpoint or user boundary/,
  );
  x.engine.pressureContexts.set(x.signal, {});
  try {
    await assert.rejects(
      x.engine.compactRegion(card.seq, card.seq, x.agent, x.signal),
      /only an existing checkpoint/,
    );
  } finally {
    x.engine.pressureContexts.delete(x.signal);
  }
  assert.equal(assertTiming(x, 1), 0);
  for (let n = 0; n < 14; n++) x.round("more" + n);
  x.end();
  x.capture();
  // Exercise the paired lifecycle on both hosts. 0.3's local-only extract
  // uses a separate prune protocol checked by #98 and #104.
  const original = x.engine.summarize.bind(x.engine);
  x.engine.summarize = async (...args) => ({
    ...(await original(...args)),
    provider: "fixture",
    model: "fixture-summary",
  });
  await x.engine.finishTurn(x.agent, x.session.snapshotEvents(), { skipCapture: true });
  assert.ok(x.session.surface.nodes.includes(card.seq));
  assert.ok(assertTiming(x, 1) > 0);
  assert.equal(c.latestFromUsage, false);
  assert.equal(c.policy.est.prevLatest, undefined);
});

test("hybrid: all ranges advertised by a long notice fit one fold (#110)", async (t) => {
  const x = await setup(t);
  for (let i = 0; i < 12; i++) {
    x.begin("phase " + i);
    x.round("work" + i);
    x.end();
  }
  x.begin("next phase");
  const req = x.notice({ contextWindow: 12000 });
  const text = req.messages.at(-1).content[0].text;
  const { matches } = await x.context({ action: "find", queries: ["INFO healthy response"] });
  const eligible = matches.map((m) => m.id);
  assert.ok(eligible.length > 8, "fixture must exercise more than eight disjoint ranges");
  const ids = [...text.split("\n")[0].matchAll(/(r\d+) \(\d+ tokens/g)].map((m) => m[1]);
  assert.deepEqual(ids, eligible.slice(0, 8));
  assert.deepEqual([...x.controller().grant.spans.keys()], ids);
  assert.match(text, /1–8 changes/);
  assert.equal(x.tool().parameters.properties.changes.maxItems, 8);
  const outer = outerCall(x);
  const fold = (list) => x.context({
    action: "fold", changes: list.map((start_id) => ({ start_id, text: "Completed " + start_id })),
  }, outer.exec);
  await assert.rejects(fold(eligible.slice(0, 9)), /Expected 1–8 changes/);
  const { folded } = await fold(ids);
  outer.finish();
  assert.equal(folded.length, 8);
});

for (const mode of ["hybrid", "pure"]) test(`${mode}: reject backwards and overlapping folds without changing the surface`, async (t) => {
  const x = await setup(t, { ...(mode === "pure" && { localCut: false }) });
  x.begin();
  for (let i = 0; i < 9; i++) x.round("work" + i);
  x.end();
  x.begin("next phase");
  x.notice({ contextWindow: 3000 });
  const ids = [...x.controller().grant.spans.keys()];
  assert.equal(ids.length, 9);
  const change = (a, b, text) => ({ start_id: ids[a], end_id: ids[b], text });
  const outer = outerCall(x);
  const fold = (changes) => x.context({ action: "fold", changes }, outer.exec);
  const pendingSeq = x.session.seq;
  await assert.rejects(fold([change(4, 1, "backwards")]), /Invalid fold range or summary/);
  await assert.rejects(fold([change(0, 5, "first"), change(5, 8, "overlap")]), /Protected or stale range/);
  assert.equal(x.session.seq, pendingSeq);
  outer.finish();
});

for (const mode of ["hybrid", "pure"]) test(`${mode}: branded transient notice, protected ranges and multi-level fold`, async (t) => {
  const x = await setup(t, { ...(mode === "pure" && { localCut: false }) });
  x.begin();
  for (let i = 0; i < 12; i++)
    x.round("work" + i, "alpha marker " + i + "\n" + "INFO ordinary record\n".repeat(1600));
  x.end();
  x.begin("next phase");
  for (let i = 0; i < 3; i++) x.round("tail" + i, "protected");
  const seq = x.session.seq;
  const req = x.notice({ contextWindow: 80000 });
  assert.equal(x.session.seq, seq);
  assert.ok(isAgentLoopRequest(req));
  assert.match(req.messages.at(-1)?.content[0].text ?? "", /<live_compact_notice>/);
  assert.equal(x.llm.stream({ messages: [], sessionId: x.session.id }).messages.length, 0);
  const { matches } = await x.context({ action: "find", queries: ["alpha marker"] });
  assert.equal(matches.length, 12);
  const change = (a, b, text) => ({ start_id: matches[a].id, end_id: matches[b].id, text });
  const outer = outerCall(x);
  const fold = (changes) => x.context({ action: "fold", changes }, outer.exec);
  const pendingSeq = x.session.seq;
  await assert.rejects(fold([change(0, 2, "first"), change(4, 8, "gap")]), /non-contiguous fold boundary/);
  assert.equal(x.session.seq, pendingSeq);
  const c = x.controller();
  observeUsage(x, { outputTokens: 2800 });
  const before = x.meter.measure(x.session).totalTokens;
  const result = await fold([change(0, 5, "first milestone"), change(6, 11, "second milestone with evidence and follow-up")]);
  outer.finish();
  assert.ok(x.meter.measure(x.session).totalTokens < before);
  assert.equal(result.folded.length, 2);
  const aTokens = c.estimate("first milestone"), bTokens = c.estimate("second milestone with evidence and follow-up");
  const first = Math.round(2800 * aTokens / (aTokens + bTokens));
  const second = Math.round(2800 * bTokens / (aTokens + bTokens));
  assert.equal(c.policy.est.ewmaCompactOut, 0.7 * (0.7 * 1000 + 0.3 * first) + 0.3 * second);
  assert.equal(c.lastOutputTokens, undefined);
  const raw = await x.context({ action: "read", target: result.folded[0], query: "alpha marker 0" });
  assert.equal(raw.lines[0].text, "alpha marker 0");
  x.round("trigger", "active work");
  const notice = x.notice({ contextWindow: 1500 });
  assert.match(notice.messages.at(-1)?.content[0].text ?? "", /x\d+/);
  assert.match(notice.messages.at(-1).content[0].text, /summary: first milestone/);
  assert.ok(c.grant.decision.piggybackFold);
  const summaries = await x.context({ action: "find", queries: ["milestone"] });
  const [a, b] = summaries.matches;
  assert.ok(a.id.startsWith("x") && b.id.startsWith("x"));
  const originalCatalog = await x.context({ action: "read", target: result.folded[0] + ":catalog" });
  const index = (options) => x.context({ action: "read", target: "fold:index", ...options });
  const misses = c.policy.est.archiveMisses;
  const page = await index({ limit: 1 });
  assert.equal(c.policy.est.archiveMisses, misses, "navigation is not a failed reuse prediction");
  assert.equal(page.totalLines, 2);
  assert.match(page.lines[0].text, /first milestone/);
  assert.ok(page.lines[0].text.endsWith(result.folded[0] + ":catalog"));
  assert.ok((await index({ offset: page.nextOffset })).lines[0].text.endsWith(result.folded[1] + ":catalog"));
  const replacement = outerCall(x);
  const nested = await x.context({
    action: "replace",
    changes: [{ start_id: a.id, end_id: b.id, text: "Combined milestones" }],
  }, replacement.exec);
  replacement.finish();
  const catalog = await x.context({ action: "read", target: nested.folded[0] + ":catalog" });
  assert.ok(catalog.lines.some((row) => row.text.includes(result.folded[0])));
  assert.ok(catalog.lines.some((row) => row.text === originalCatalog.lines[0].text));
  const visible = await index({ query: "Combined milestones" });
  assert.equal(visible.totalLines, 1, "replaced cards are not top-level results");
  assert.ok(visible.lines[0].text.endsWith(nested.folded[0] + ":catalog"));
  const children = catalog.lines.filter((row) => row.text.endsWith(":catalog"));
  assert.deepEqual(children.map((row) => row.text.split(" → ").at(-1)), result.folded.map((id) => id + ":catalog"));
  assert.ok(originalCatalog.lines.length > 1);
  assert.ok(!catalog.lines.some((row) => row.text === originalCatalog.lines[1].text), "no flattened child catalog");
  assert.deepEqual(await x.context({ action: "read", target: children[0].text.split(" → ").at(-1) }), originalCatalog);
  const links = catalog.lines.filter((row) => row.text.startsWith("- Prior summary"));
  assert.equal(links.length, 2);
  const evidence = await x.context({ action: "read", target: links[0].text.split(" → ").at(-1) });
  assert.ok(evidence.lines.some((row) => row.text.includes("first milestone")));
  assert.ok(!evidence.lines.some((row) => row.text.includes("second milestone")));
  const combined = x.session.snapshotEvents().find((e) => e.data.source?.foldId === nested.folded[0].slice(5));
  const directory = combined.data.content
    .map((b) => b.text)
    .join("\n")
    .split("<penro_directory>")[1];
  assert.ok(directory.includes(originalCatalog.lines[0].text));
  assert.equal(assertTiming(x, 3), 0);
  x.end();
  if (x.engine.answeredRoute != null) await (await persist(x)).reopen();
});

test("hybrid: fold guidance explains independent work and summary order (#116)", async (t) => {
  const x = await setup(t);
  for (let i = 0; i < 3; i++) {
    x.begin("task " + i);
    x.round("task" + i);
    x.end();
  }
  x.begin("next");
  const notice = x.notice({ contextWindow: 3000 }).messages.at(-1).content[0].text;
  const ids = [...x.controller().grant.spans.keys()];
  assert.equal(ids.length, 3);
  assert.match(notice, /Each listed entry .* separate surface block/);
  assert.match(notice, /Never span start_id\.\.end_id across entries/);
  assert.match(notice, /listed order without skipping/);
  assert.match(notice, /1–8 changes/);
  const outer = outerCall(x);
  const go = (items, exec) => x.context({ action: "fold", changes: items.map((id) => ({
    start_id: id, text: "Complete " + id,
  })) }, exec);
  const before = x.session.seq;
  const user = x.session.snapshotEvents().find((e) => e.type === "user/message" && e.data.content[0].text === "task 1");
  const crossed = "r" + String(user.seq).padStart(6, "0");
  await assert.rejects(x.context({ action: "fold", changes: [{
    start_id: ids[0], end_id: ids[1], text: "wrong",
  }] }, outer.exec), new RegExp(`Protected or stale range: ${ids[0]}\\.\\.${ids[1]} crosses unlisted user group ${crossed}; submit separate changes`));
  assert.equal(x.controller().grant.retryStep, outer.event.seq);
  await assert.rejects(go([ids[2], ids[0]], outer.exec), (e) => /non-contiguous fold boundary.*work/.test(e.message) && e.message.includes(ids[1]));
  assert.equal(x.session.seq, before);
  outer.finish();
  assert.equal(x.notice({ contextWindow: 3000 }).messages.length, 0);
  x.end();
  x.begin("continue");
  x.controller().observe({ type: "turn/start" }, x.session);
  x.notice({ contextWindow: 3000 });
  const next = outerCall(x);
  assert.equal((await go(ids.slice(0, 2), next.exec)).folded.length, 2);
  next.finish();
});

test("hybrid: active service, stand-down, disabled settings and teardown", async (t) => {
  const x = await setup(t);
  x.begin();
  const inactive = { ...x.agent, ctx: { get: () => ({}) } };
  assert.equal((await ingress(x, "inactive", huge, "bash", { exec: { agent: inactive } })).content, undefined);
  await assert.rejects(x.context({ action: "find", queries: ["test"] }, { agent: inactive }), /active/);
  x.engine.standDown = () => true;
  assert.equal((await ingress(x, "peer", huge)).content, undefined);
  x.engine.standDown = () => false;
  x.engine.liveConfig = { ingressOffload: false, stageFold: false };
  assert.equal((await ingress(x, "off", huge)).content, undefined);
  assert.equal(x.notice().messages.length, 0);
  x.engine.liveConfig = {};
  assert.equal(
    (
      await ingress(x, "vault", huge, "read", {
        exec: { arguments: { file_path: join(shadowDirectory(), "secret") } },
      })
    ).content,
    undefined,
  );
  assert.equal((await ingress(x, "source", "x".repeat(44000), "read")).content, undefined);
  x.engine.clearSessionTables();
  assert.equal(x.tool(), null);
  assert.equal((await ingress(x, "retired", huge)).content, undefined);
});

test("quality: disjoint fold changes cannot jointly revive an open todo (#114)", async (t) => {
  for (const [action, order] of [["fold", [1, 2]], ["replace", [2, 1]]]) {
    const x = await setup(t);
    x.begin();
    for (const [i, status] of ["pending", "completed", "completed"].entries()) {
      x.round("list-" + i, "record\n".repeat(2500), "todo_write", {
        todos: [{ content: "task", status }],
      });
    }
    x.end();
    x.begin("continue");
    x.notice({ contextWindow: 3000 });
    const ids = [...x.controller().grant.spans.keys()];
    assert.equal(ids.length, 3);
    const outer = outerCall(x);
    const before = x.session.seq;
    const nodes = [...x.session.surface.nodes];
    const fold = (items) => x.context({ action, changes: items.map((i) => ({
      start_id: ids[i], text: "Completed tasks",
    })) }, outer.exec);
    await assert.rejects(fold(order), /Combined fold would remove or revive an open todo list/);
    assert.equal(x.controller().grant.retryStep, outer.event.seq);
    assert.equal(x.session.seq, before);
    assert.deepEqual(x.session.surface.nodes, nodes);
    const dir = sessionDir(shadowDirectory(), x.session.id);
    assert.ok(!fs.existsSync(dir) || !fs.readdirSync(dir).some((name) => name.startsWith("fold-")));
    // Removing the older two updates keeps the newest completed list visible.
    assert.equal((await fold([0, 1])).folded.length, 2);
    outer.finish();
    x.end();
    if (x.engine.answeredRoute != null) await (await persist(x)).reopen();
  }
});

test("quality: keep genuine user constraints despite echoes; compact only exact repeated highlights", async () => {
  const { buildCard, pointerOnlyText } = await import("../plan.js");
  const line = "必须保留原始版本。";
  const edit = "改为保留第二版。";
  const user = (seq, text) => ({ seq, text, role: "user", source: { kind: "user" } });
  const users = [user(1, line), user(2, line), user(3, edit), user(4, line)];
  const card = buildCard("", line, users);
  assert.equal(card.ok, true);
  const highlights = card.text.split("Kept lines:\n").at(-1).split("\n工具证据:")[0];
  assert.deepEqual(highlights.split("\n"), [line, edit, line].map((s) => "- [user] " + s));
  for (const text of [card.text, pointerOnlyText(users)]) {
    const quoted = text.split("\n").filter((s) => s.startsWith("seq "));
    assert.deepEqual(quoted, users.map((u) => `seq ${u.seq}: ${JSON.stringify(u.text)}`));
  }
  const mixed = buildCard("", "", [user(5, line), { role: "tool", text: line, seq: 7, toolCallId: "cmd" }]);
  assert.ok(mixed.text.includes("- [user] " + line));
  assert.ok(mixed.text.includes("- [tool] " + line));
  const distinct = buildCard("", "", [user(6, "first\n" + line), user(7, line + "\nsecond")]);
  assert.equal(distinct.text.split("- [user] " + line).length - 1, 2);
  const notice = { role: "user", pluginNotice: true, text: line, seq: 8 };
  assert.ok(!buildCard("", "", [notice]).text.includes("- [user] " + line));
});

test("hybrid: archive failure, active todo and sibling calls cannot change a surface", async (t) => {
  const x = await setup(t);
  x.begin();
  x.round("todo", "count: 1", "todo_write", { todos: [{ content: "unfinished", status: "in_progress" }] });
  for (let i = 0; i < 12; i++) x.round("huge" + i, "marker\n" + "tool execution ok\n".repeat(1300));
  x.end();
  x.begin();
  x.notice({ contextWindow: 50000 });
  const { matches } = await x.context({ action: "find", queries: ["marker", "unfinished"] });
  assert.ok(matches.length && matches.every((m) => !m.cue.includes("unfinished")));
  const change = { start_id: matches[0].id, end_id: matches.at(-1).id, text: "Complete." };
  const outer = outerCall(x);
  const before = [...x.session.surface.nodes];
  const args = { action: "fold", changes: [change] };
  await assert.rejects(x.context(args, { ...outer.exec, parent: {}, rootCallId: "unmatched" }), /alone/);
  const root = shadowDirectory();
  const bad = join(x.root, "plain");
  fs.writeFileSync(bad, "file");
  process.env.SPINE_SHADOW_DIR = bad;
  try {
    await assert.rejects(x.context(args, outer.exec));
  } finally {
    process.env.SPINE_SHADOW_DIR = root;
  }
  assert.deepEqual(x.session.surface.nodes, before);
  outer.finish();
});

test("hybrid: preflight refuses an oversized second archive before writing the first", async (t) => {
  const previous = process.env.SPINE_SHADOW_MAX_BYTES;
  t.after(() => {
    if (previous === undefined) delete process.env.SPINE_SHADOW_MAX_BYTES;
    else process.env.SPINE_SHADOW_MAX_BYTES = previous;
  });
  const x = await setup(t);
  process.env.SPINE_SHADOW_MAX_BYTES = "100000";
  x.begin();
  x.round("first", "first archive evidence\n".repeat(400));
  x.round("oversized", "oversized archive evidence\n".repeat(6000));
  x.end();
  x.begin("next phase");
  x.notice({ contextWindow: 12000 });
  const c = x.controller(), ids = [...c.grant.spans.keys()];
  assert.equal(ids.length, 2);
  const outer = outerCall(x);
  await assert.rejects(x.context({ action: "fold", changes: [] }, outer.exec), /Expected 1–8 changes/);
  assert.equal(c.grant.retryStep, outer.event.seq);
  const dir = sessionDir(shadowDirectory(), x.session.id);
  const nodes = [...x.session.surface.nodes], seq = x.session.seq;
  const foldCount = x.engine.stateFor(x.agent).stageFoldCount;
  const files = () => fs.existsSync(dir) ? fs.readdirSync(dir) : [];
  const before = files();
  const unlink = t.mock.method(fs, "unlinkSync");
  const grant = c.grant;
  await assert.rejects(x.context({ action: "fold", changes: ids.map((start_id) => ({
    start_id, text: "Completed " + start_id,
  })) }, outer.exec), /Unknown or unavailable session archive/);
  assert.ok(!unlink.mock.calls.some((c) => String(c.arguments[0]).startsWith(join(dir, "fold-"))));
  unlink.mock.restore();
  assert.deepEqual(files(), before);
  assert.deepEqual(x.session.surface.nodes, nodes);
  assert.equal(x.session.seq, seq);
  assert.equal(grant.retryStep, undefined, "archive admission must consume any validation retry");
  assert.equal(c.grant, null);
  assert.equal(x.engine.stateFor(x.agent).stageFoldCount, foldCount);
  outer.finish();
});

async function foldFixture(t) {
  const x = await setup(t);
  x.begin();
  x.round("ptc-source", "PTC evidence\n".repeat(8000));
  x.end();
  x.begin("next phase");
  x.notice({ contextWindow: 12000 });
  const c = x.controller();
  assert.ok(c.grant);
  const [id] = c.grant.spans.keys();
  return { x, c, changes: [{ start_id: id, text: "Completed stage and evidence." }] };
}

function ptcEvent(x, type, outerId, subCallId, name = "live_compact_context") {
  return x.append(type, { rootCallId: outerId, parentCallId: outerId, subCallId, name, arguments: {},
    ...(type === "tool/ptc-dispatch" && { isError: false, content: [block("done")] }),
  });
}

function guardReason(x, extra) {
  const exec = { agent: x.agent, name: "bash", arguments: {}, signal: x.signal, ...extra };
  const denial = typeof x.tools.guardReason === "function" ? x.tools.guardReason(exec)
    : x.tools.checkGuards(exec);
  // 0.2.2 returns a reason string, 0.3+ wraps it in a denial object.
  return typeof denial === "string" ? denial : denial?.reason;
}

for (const action of ["fold", "replace"]) {
  test(`hybrid PTC: solo ${action} retains its outer call and seals every later context action`, async (t) => {
    const { x, c, changes } = await foldFixture(t);
    const outer = outerCall(x, { name: "run_code" });
    const exec = { parent: {}, rootCallId: outer.exec.callId, callId: outer.exec.callId + ":ptc:1" };
    ptcEvent(x, "tool/ptc-dispatch-start", exec.rootCallId, exec.callId);
    const result = await x.context({ action, changes }, exec);
    assert.equal(result.folded.length, 1);
    assert.ok(x.session.surface.nodes.includes(outer.event.seq), "pending outer assistant remains on the surface");
    const nodes = [...x.session.surface.nodes], seq = x.session.seq;
    const metrics = [x.engine.stateFor(x.agent).stageFoldCount, x.engine.stateFor(x.agent).recallCount,
      x.engine.stateFor(x.agent).ingressOffloadCount, c.policy.est.archiveMisses, c.pending.size];
    for (const suffix of ["", ":next"]) for (const action of ["read", "find", "fold", "replace"]) {
      await assert.rejects(x.context({ action, target: result.folded[0], queries: ["PTC"], changes },
        { ...exec, callId: exec.callId + suffix }), /Fold must be called alone/);
    }
    const sibling = { parent: {}, rootCallId: exec.rootCallId, callId: exec.rootCallId + ":ptc:2" };
    assert.equal(guardReason(x, sibling), "Fold must be called alone");
    assert.equal(guardReason(x, { callId: "unrelated", rootCallId: "unrelated" }), undefined);
    assert.equal((await ingress(x, sibling.callId, huge, "bash", { exec: sibling })).content, undefined);
    assert.deepEqual(x.session.surface.nodes, nodes);
    assert.equal(x.session.seq, seq);
    assert.deepEqual([x.engine.stateFor(x.agent).stageFoldCount, x.engine.stateFor(x.agent).recallCount,
      x.engine.stateFor(x.agent).ingressOffloadCount, c.policy.est.archiveMisses, c.pending.size], metrics);
    ptcEvent(x, "tool/ptc-dispatch", exec.rootCallId, exec.callId);
    outer.finish();
    if (x.engine.answeredRoute != null) await (await persist(x)).reopen();
  });

  test(`hybrid PTC: ${action} rejects stale, multiple, and prior sibling calls without a replacement`, async (t) => {
    for (const scenario of ["missing", "stale", "multi", "unfinished-multi", "non-ptc-parent", "same-id-parent", "sibling-start", "sibling-result"]) {
      await t.test(scenario, async (t) => {
        const { x, c, changes } = await foldFixture(t);
        let unfinished;
        if (scenario === "unfinished-multi") unfinished = outerCall(x, { name: "bash",
          siblings: [{ id: "unfinished-sibling", name: "read", arguments: "{}" }],
        });
        let outer;
        if (unfinished) {
          const id = "pending-compact";
          const data = unfinished.event.data;
          const event = x.append("assistant/message", { ...data, message: { ...data.message,
            content: [{ type: "tool-call", id, name: "run_code", arguments: "{}" }],
          } }, { surfaceOp: "append" });
          outer = { event, exec: { callId: id, rootCallId: id } };
        } else if (scenario !== "missing") outer = outerCall(x, { name: scenario === "non-ptc-parent" ? "live_compact_context" : "run_code",
          ...(scenario === "multi" && { siblings: [{ id: "parallel-outer", name: "run_code", arguments: "{}" }] }),
        });
        const rootCallId = scenario === "stale" ? "older-root" : outer?.exec.callId ?? "absent-root";
        const exec = { parent: {}, rootCallId, callId: scenario === "same-id-parent" ? rootCallId : rootCallId + ":ptc:1" };
        if (scenario.startsWith("sibling-")) ptcEvent(x,
          scenario === "sibling-start" ? "tool/ptc-dispatch-start" : "tool/ptc-dispatch",
          rootCallId, rootCallId + ":ptc:0", "bash");
        const nodes = [...x.session.surface.nodes], seq = x.session.seq;
        await assert.rejects(x.context({ action, changes }, exec), /Fold must be called alone/);
        assert.deepEqual(x.session.surface.nodes, nodes);
        assert.equal(x.session.seq, seq);
        assert.ok(!c.sealed(exec));
        assert.equal(x.session.snapshotEvents().some((e) => e.data.source?.kind === "spine-fold"), false);
        outer?.finish?.();
        unfinished?.finish();
      });
    }
  });
}

test("hybrid PTC: seal is installed before append callbacks and remains while durable flush is pending", async (t) => {
  const { x, c, changes } = await foldFixture(t);
  const outer = outerCall(x, { name: "run_code" });
  const exec = { parent: {}, rootCallId: outer.exec.callId, callId: outer.exec.callId + ":ptc:1" };
  ptcEvent(x, "tool/ptc-dispatch-start", exec.rootCallId, exec.callId);
  const sibling = { ...exec, callId: exec.rootCallId + ":ptc:2" };
  let release, atAppend;
  x.ctx.sessions.flush = () => new Promise((resolve) => { release = resolve; });
  const append = x.session.append.bind(x.session);
  x.session.append = (type, ...rest) => {
    if (type === "compaction/prune") atAppend = guardReason(x, sibling);
    return append(type, ...rest);
  };
  const fold = x.context({ action: "fold", changes }, exec);
  assert.equal(atAppend, "Fold must be called alone");
  assert.equal(typeof release, "function");
  assert.equal(c.busy, true);
  assert.equal(guardReason(x, sibling), "Fold must be called alone");
  await assert.rejects(x.context({ action: "find", queries: ["PTC"] }, sibling), /Fold must be called alone/);
  release();
  await fold;
  assert.equal(c.busy, false);
  ptcEvent(x, "tool/ptc-dispatch", exec.rootCallId, exec.callId);
  outer.finish();
});

test("hybrid PTC: notices use the exact transport guidance only for a sole run_code surface", async (t) => {
  const { x, c } = await foldFixture(t);
  const native = "Call live_compact_context alone with action='fold', changes=[{start_id,end_id?,text}]. Use find to inspect groups.";
  const ptc = "Call run_code alone with only await tools.live_compact_context({action:'fold',changes:[{start_id,end_id,text}]}). Use tools.live_compact_context({action:'find',queries:[...]}) to inspect groups.";
  const service = x.engine.hostService.bind(x.engine);
  for (const api of ["getAll", "wireSchemas"]) for (const names of [["run_code"], ["run_code", "read"], ["read"]]) {
    const tools = {
      get(name, agent) { assert.equal(agent, x.agent); return names.includes(name) ? { name } : undefined; },
      [api](agent) { assert.equal(agent, x.agent); const entries = names.map((name) => ({ name }));
        return api === "wireSchemas" ? { schemas: entries } : entries; },
    };
    x.engine.hostService = (name) => name === "tools" ? tools : service(name);
    c.invalidateGrant();
    const text = x.notice({ contextWindow: 12000 }).messages.at(-1).content[0].text;
    assert.ok(text.includes(names.length === 1 && names[0] === "run_code" ? ptc : native));
    assert.equal(text.includes(ptc), names.length === 1 && names[0] === "run_code");
  }
});

test("hybrid: a fresh reader can read a pre-existing raw result on its first call", async (t) => {
  const { execFileSync } = await import("node:child_process");
  const x = await setup(t);
  x.begin();
  x.round("earlier", "synthetic first line\nmore", "run_code");
  x.end();
  x.capture();
  const code = [
    'import { readArchive } from "./penro-vault.js";',
    'import assert from "node:assert/strict";',
    'const message = { toolCallId: "earlier", content: [{ type: "text", text: "synthetic first line\\nmore" }] };',
    'const session = { id: process.argv[1], snapshotEvents: () => [{ type: "tool/result", data: { message } }] };',
    'const read = () => readArchive(session, { target: "earlier", limit: 1 }, (s) => s.length);',
    'assert.equal(read().lines[0].text, "synthetic first line");',
    'assert.equal(read().lines[0].text, "synthetic first line");',
  ].join("\n");
  execFileSync(process.execPath, ["--input-type=module", "-e", code, x.session.id], {
    cwd: new URL("../", import.meta.url), stdio: "pipe",
  });
});

test("hybrid: exact long-line pagination, SHA tampering and bounded stats", async (t) => {
  const x = await setup(t);
  x.begin();
  const line = "0123456789".repeat(13000);
  const target = "ingress:long";
  assert.ok((await ingress(x, "long", line)).content);
  const page = await x.context({ action: "read", target });
  assert.equal(page.nextOffset, 1);
  assert.ok(page.nextColumn > 0);
  assert.ok(x.controller().estimate(JSON.stringify(page)) <= 4000);
  const next = await x.context({ action: "read", target, offset: page.nextOffset, column: page.nextColumn });
  assert.equal(next.lines[0].text, line.slice(page.nextColumn, page.nextColumn + next.lines[0].text.length));
  const dir = sessionDir(shadowDirectory(), x.session.id);
  const file = join(
    dir,
    fs.readdirSync(dir).find((n) => n.endsWith(".raw")),
  );
  fs.appendFileSync(file, "!");
  await assert.rejects(x.context({ action: "read", target }));
  const { execFileSync } = await import("node:child_process");
  const stats = (...flags) =>
    execFileSync(process.execPath, ["bin/dsh-live-compact.js", "stats", ...flags], { encoding: "utf8" });
  const measured = JSON.parse(stats("--json"));
  assert.equal(measured.ingressOffloadCount, 1);
  assert.equal(measured.recallCount, 2);
  assert.match(stats(), /^cuts 0\nsaved 0\nrewrite 0\ningress 1 /);
});

test("hybrid: ingress keeps the actual shell exit status at the preview boundary", async (t) => {
  const { buildCard, exitCodeOf, isToolFailure, toolEvidenceLine } = await import("../plan.js");
  const x = await setup(t);
  x.begin();
  const log = "ordinary output\n".repeat(2100);
  const foreground = (exitCode) => ({ value: { kind: "foreground", exitCode } });
  for (const [id, tool, original, result, expected] of [
    ["legacy", "bash", log + "[exit code: 1]", {}, 1],
    ["win", "pwsh", log.trimEnd() + "\r\n[exit code: -1]\r\n", foreground(-1), -1],
    ["value", "bash", log, foreground(7), 7],
    ["zero", "pwsh", log + "[exit code: 9]", foreground(0), 0],
    ["old-style", "shell", log + "[Command finished with exit code 3]", {}, 3],
    ["json", "pwsh", JSON.stringify({ kind: "foreground", stdout: { text: log }, exitCode: 2 }), {}, 2],
    ["quoted", "bash", log + "[exit code: 1]\nmore output", {}, null],
    ["file", "read", log.repeat(3) + "[exit code: 1]", {}, null],
    ["explicit", "bash", log, { isError: true }, null],
    ["cancelled", "pwsh", log, { value: { kind: "foreground", exitCode: 0, timedOut: true } }, null],
    ["background", "bash", log + "[exit code: 9]", { value: { kind: "promoted" } }, null],
  ]) {
    const saved = x.controller()?.state.ingressSavedTokens ?? 0;
    const out = await ingress(x, id, original, tool, { result });
    assert.ok(out.content, id);
    const text = out.content[0].text;
    const c = x.controller();
    assert.equal(c.state.ingressSavedTokens - saved, c.estimate(original) - c.estimate(text), id);
    assert.ok(text.includes(`[shadow:ingress:${id}]`));
    if (expected !== null) assert.ok(text.endsWith(`\n[exit code: ${expected}]`), id);
    if (id === "win") {
      assert.equal(text.split("[exit code: -1]").length, 2);
      assert.ok(!text.includes("\r\n[shadow:"));
    }
    assert.equal(exitCodeOf(text), expected, id);
    const failed = !!result.isError || (expected !== null && expected !== 0);
    assert.equal(isToolFailure(text, result.isError), failed, id);
    const span = { role: "tool", toolCallId: id, name: tool, text, turn: 1, isError: !!result.isError };
    const evidence = toolEvidenceLine(span);
    assert.equal(evidence.includes("失败"), failed, id);
    if (expected === 0) assert.match(evidence, /退出 0/);
    const card = buildCard(text, "", [span]);
    assert.ok(card.text.includes(evidence), id);
    if (failed) assert.ok(!card.text.includes(`完成 [${id}]`));
    if (id === "legacy") {
      assert.equal(text.split("[exit code: 1]").length, 2);
      const tail = await x.context({ action: "read", target: "ingress:legacy#L2101" });
      assert.equal(tail.lines[0].text, "[exit code: 1]");
      assert.equal(tail.totalLines, 2101);
    }
  }
});

test("hybrid: a promoted shell still has a terminal receipt after ingress without job events", async (t) => {
  const { collectJobs, toolEvidenceLine } = await import("../plan.js");
  const x = await setup(t);
  x.begin();
  const marker = "[still running after 500ms; moved to background job pwsh-2]";
  const receipt = marker + "\r\n[hint: description omitted; include a short summary next time]";
  const original = "working\r\n".repeat(5000) + receipt + "\r\n";
  const out = await ingress(x, "promote", original, "pwsh", { result: { value: { kind: "promoted" } } });
  const text = out.content[0].text;
  assert.ok(text.endsWith(receipt));
  assert.equal(text.split(marker).length, 2);
  const jobs = collectJobs([
    { type: "tool/call", data: { name: "pwsh", callId: "promote" } },
    { type: "tool/result", data: { message: { toolCallId: "promote", content: out.content } } },
  ]);
  assert.deepEqual(jobs.map(j => [j.jobId, j.open]), [["pwsh-2", true]]);
  assert.equal(toolEvidenceLine({ name: "pwsh", text, toolCallId: "promote" }), "");
});

test("hybrid: dynamic tool ingress, exact read/error boundaries and request pricing", async (t) => {
  const x = await setup(t);
  x.begin();
  x.notice({ cost: { input: 2, cacheWrite: 3, cacheRead: 0.5, output: 8 } });
  const c = x.controller();
  const medium = "ok more\n".repeat(1800);
  assert.ok(c.estimate(medium) >= 2500 && c.estimate(medium) <= 5000);
  for (const name of ["bash", "job_output", "mcp__test__search", "grep", "glob", "fs_search", "ls", "web"]) {
    const out = await ingress(x, name, medium, name);
    assert.ok(out.content?.[0].text.includes("[shadow:ingress:" + name + "]"), name);
  }
  assert.equal(c.cacheWriteMultiplier, 1.5);
  assert.equal(c.policy.cfg.cacheWriteMultiplier, 1.5);
  assert.deepEqual(c.rates, [2, 0.5, 8]);
  assert.equal(c.policy.cfg.readHardCapTokens, undefined);
  for (const [cw, expected] of [[1.75, 1.75], [0, 1], [-1, 1], [Infinity, 1]]) {
    c.configure(x.agent, { cacheWriteMultiplier: cw, cost: { input: 1, cacheWrite: 2 } });
    assert.equal(c.policy.cfg.cacheWriteMultiplier, expected);
  }
  const exact = (n) => {
    const text = "x".repeat(4 * (n - c.estimate("xxxx") + 1));
    assert.equal(c.estimate(text), n);
    return text;
  };
  const cap = POLICY_PRIORS.DEFAULT_READ_HARD_CAP, floor = POLICY_PRIORS.ERROR_INGRESS_FLOOR_TOKENS;
  for (const name of ["read", "read_file", "view", "fs_read", "str_replace_editor"]) {
    const opts = { exec: { arguments: { command: "view", path: "docs.md" } } };
    assert.equal((await ingress(x, name, exact(cap), name, opts)).content, undefined);
    assert.ok((await ingress(x, name, exact(cap + 1), name, opts)).content);
  }
  const error = { result: { isError: true } };
  assert.equal((await ingress(x, "err", exact(floor), "bash", error)).content, undefined);
  assert.ok((await ingress(x, "err", exact(floor + 1), "bash", error)).content);
  const vault = { exec: { arguments: { command: "cat " + shadowDirectory() + "/a.raw" } } };
  assert.equal((await ingress(x, "recursion", huge, "bash", vault)).content, undefined);
  x.engine.liveConfig = { ingressMinTokens: 5000 };
  assert.equal((await ingress(x, "override", medium)).content, undefined);
  x.engine.liveConfig = { ingressMinTokens: 100000 };
  assert.ok((await ingress(x, "longer", "x".repeat(200001))).content);
});

test("job evidence: examples cannot start jobs or hide completed tool evidence", async () => {
  const { backgroundJobId, buildCard, collectJobs, jobCardLines, toolEvidenceLine } = await import("../plan.js");
  const started = "started background job bash-9";
  const promoted = "[still running after 1000ms; moved to background job pwsh-91]";
  const hint = "[hint: description omitted; include a short summary next time]";
  const pair = (name, text, isError = false) => [
    { type: "tool/call", data: { callId: "id", name, turn: 3, arguments: "{}" } },
    { type: "tool/result", data: { message: { role: "tool", toolCallId: "id", content: [block(text)], isError } } },
  ];
  for (const [name, text, isError = false] of [
    ["run_code", `Example from unit test: "${started}"`],
    ["bash", `notes:\n${started}\nmore notes`],
    ["pwsh", `Example: ${promoted}`],
    ["bash", `${promoted}\n[exit code: 1]`],
    ["bash", `${started} (example)`],
    ["read", started],
    ["grep", promoted],
    ["bash", started, true],
  ]) {
    const records = collectJobs(pair(name, text, isError));
    assert.deepEqual(records, [], text);
    assert.deepEqual(jobCardLines(records, { startTurn: 4, endTurn: 4 }), []);
    const span = { role: "tool", name, text, isError, turn: 3, toolCallId: "id" };
    const evidence = toolEvidenceLine(span);
    assert.ok(evidence.includes("[id]"));
    assert.ok(buildCard(text, "", [span], { jobs: records }).text.includes(evidence));
  }
  assert.equal(backgroundJobId(`Example from unit test: "${started}"`), "");
  assert.equal(backgroundJobId(started + "\n"), "bash-9");
  assert.equal(backgroundJobId(promoted), "pwsh-91");
  for (const [name, text, id] of [
    ["bash", started, "bash-9"],
    ["terminal_send", started, "bash-9"],
    ["pwsh", `${started}\r\n${hint}\r\n`, "bash-9"],
    ["pwsh", `partial output\n${promoted}\n${hint}`, "pwsh-91"],
  ]) {
    const jobs = collectJobs(pair(name, text));
    assert.equal(jobs.length, 1);
    assert.equal(jobs[0].jobId, id);
    assert.equal(jobs[0].open, true);
    assert.equal(toolEvidenceLine({ name, text, toolCallId: "id" }), "");
  }
  const registered = { type: "job/registered", data: { jobId: "real", toolCall: { callId: "id" }, turn: 3 } };
  const settled = { type: "job/settled", data: { ...registered.data, turn: 4, status: "failed" } };
  // Old logs may contain a start result and a settlement but no registration.
  const legacy = collectJobs([...pair("bash", started), { ...settled, data: { ...settled.data, jobId: "bash-9" } }]);
  assert.deepEqual(legacy.map((j) => [j.startTurn, j.endTurn, j.status]), [[3, 4, "failed"]]);
  for (const input of [[registered, ...pair("bash", started), settled], [...pair("bash", started), registered, settled]]) {
    const jobs = collectJobs(input);
    assert.deepEqual(jobs.map((j) => [j.jobId, j.open, j.status]), [["real", false, "failed"]]);
  }
  const reused = collectJobs([...pair("read", started), ...pair("shell", promoted), ...pair("grep", started)]);
  assert.deepEqual(reused.map(j => j.jobId), ["pwsh-91"]);
  assert.match(toolEvidenceLine({ name: "bash", text: started, backgroundStart: true, isError: true, toolCallId: "id" }), /失败/);
});

test("job evidence: late registration and settlement-only logs preserve the cut containing the start", async () => {
  const { buildCard, collectJobs } = await import("../plan.js");
  const data = { turn: 3, jobId: "bash-9", toolCall: { callId: "id" }, label: "build" };
  const text = "started background job bash-9";
  const registered = { seq: 5, type: "job/registered", data };
  const settled = { seq: 8, type: "job/settled", data: { ...data, status: "failed" } };
  for (const lifecycle of [[registered, settled], [settled]]) {
    const jobs = collectJobs([
      { seq: 1, type: "tool/call", data: { turn: 3, name: "bash", callId: "id" } },
      { seq: 2, type: "tool/result", data: { message: { toolCallId: "id", content: text } } },
      ...lifecycle,
    ]);
    assert.deepEqual(jobs.map(j => [j.jobId, j.startSeq, j.endSeq, j.status]), [["bash-9", 2, 8, "failed"]]);
    const card = (seq) => buildCard("", "", [
      { role: "tool", name: "bash", turn: 3, callSeq: seq - 1, seq, toolCallId: "id", text: seq === 2 ? text : "ok" },
    ], { jobs, midTurn: true }).text;
    assert.match(card(2), /后台任务 bash-9.*failed/);
    assert.match(card(8), /后台任务 bash-9.*failed/);
    assert.doesNotMatch(card(12), /后台任务 bash-9/);
  }
});

test("hybrid: turn expiration, per-step path reuse, and vault isolation", async (t) => {
  const x = await setup(t);
  x.begin();
  await ingress(x, "expired", huge);
  const c = x.controller(), policy = c.policy;
  const initial = policy.getOffloadPrior();
  const step = (...tools) => c.observe({ type: "assistant/message", data: { message: {
    content: tools.map(([name, args]) => ({ type: "tool-call", name, arguments: JSON.stringify(args) })),
  } } }, x.session);
  step(["bash", { command: "cat src/a.ts src/a.ts x.jsonl util.cpp" }], ["read", { path: "Makefile" }]);
  assert.deepEqual([...c.lastRead.keys()], ["src/a.ts", "x.jsonl", "util.cpp", "Makefile"]);
  step(["grep", { path: "src/a.ts" }], ["edit", { file_path: "src/a.ts" }]);
  assert.equal(policy.getReuseTau(), 7.5 + 0.25 / Math.LN2);
  const tau = policy.getReuseTau();
  step(["edit", { file_path: "src/a.ts" }], ["live_compact_context", { query: "ignored.md" }],
    ["bash", { command: "cat " + shadowDirectory() + "/secret.txt visible.go" }],
    ["grep", { path: "compaction-spine/a.ts" }], ["read", { path: "spine-shadow/b.ts" }]);
  assert.ok(policy.getReuseTau() < tau);
  assert.deepEqual([...c.lastRead.keys()], ["x.jsonl", "util.cpp", "Makefile", "src/a.ts", "visible.go"]);
  c.observe({ type: "turn/start" }, x.session);
  assert.equal(c.lastRead.size, 0);
  assert.equal(c.pending.size, 0);
  assert.ok(policy.getOffloadPrior() < initial);
  assert.equal(policy.est.offloadBeta, 10);
  step(["bash", { command: "cat src/a.ts" }]);
  assert.equal(policy.est.archiveMisses, 0);
});

test("hybrid: reuse keeps complete paths and excludes custom shadow roots (#115)", async (t) => {
  const x = await setup(t);
  x.begin();
  x.notice();
  const c = x.controller();
  const root = process.env.SPINE_SHADOW_DIR;
  t.after(() => { process.env.SPINE_SHADOW_DIR = root; });
  const step = (args, name = "read") => c.observe({ type: "assistant/message", data: { message: {
    content: [{ type: "tool-call", name, arguments: JSON.stringify(args) }],
  } } }, x.session);
  const tau = c.policy.getReuseTau();
  step({ path: "C:/项目甲/src/example.ts".replaceAll("/", "\\") });
  step({ file_path: "C:/项目乙/src/example.ts" }, "edit");
  assert.equal(c.policy.getReuseTau(), tau);
  step({ path: "甲/含 空格(1)/几何.cpp" });
  step({ path: "src/config (old)/Makefile" });
  assert.deepEqual([...c.lastRead.keys()], [
    "C:/项目甲/src/example.ts", "C:/项目乙/src/example.ts", "甲/含 空格(1)/几何.cpp", "src/config (old)/Makefile",
  ]);
  step({ file_path: "C:/项目甲/src/example.ts" });
  assert.notEqual(c.policy.getReuseTau(), tau);
  for (const folder of ["cache area", "项目甲", "cache(v1)"]) {
    c.lastRead.clear();
    const vault = process.env.SPINE_SHADOW_DIR = `C:/demo/${folder}/shadow`;
    step({ path: vault + "/secret.txt" });
    step({ command: `cat "${vault}/secret.txt" visible.go` }, "bash");
    step({ command: `cat ${vault}/secret.txt unquoted.ts` }, "bash");
    step({ command: `cat 'src/中文 (a)/test.py' "other path.js"` }, "bash");
    assert.deepEqual([...c.lastRead.keys()], ["visible.go", "unquoted.ts", "src/中文 (a)/test.py", "other path.js"]);
  }
});

test("hybrid: Windows drive and 8.3 names preserve vault boundaries in reuse samples", async (t) => {
  const x = await setup(t);
  x.begin();
  x.notice();
  const controller = x.controller();
  const previous = process.env.SPINE_SHADOW_DIR;
  try {
    const root = "C:\\Users\\RUNNER~1\\AppData\\Local\\Temp\\hybrid\\shadow";
    process.env.SPINE_SHADOW_DIR = root;
    const args = { command: "cat " + root + "\\secret.txt C:\\src\\RUNNER~1\\visible.go" };
    const call = { type: "tool-call", name: "bash", arguments: JSON.stringify(args) };
    controller.observe({ type: "assistant/message", data: { message: { content: [call] } } }, x.session);
    assert.deepEqual([...controller.lastRead.keys()], ["C:/src/RUNNER~1/visible.go"]);
  } finally {
    process.env.SPINE_SHADOW_DIR = previous;
  }
});

test("hybrid: step zero and heuristic-to-provider transition add no artificial burst", async (t) => {
  const x = await setup(t);
  x.begin();
  x.notice();
  const c = x.controller(), est = c.policy.est;
  assert.equal(est.stageCalls, 0);
  assert.equal(est.prevLatest, undefined);
  const old = [...est.deltas];
  x.round("first", "ok");
  x.notice();
  assert.equal(est.prevLatest, x.meter.measure(x.session).totalTokens);
  x.round("second", "ok");
  observeUsage(x, { inputTokens: 10700 });
  assert.equal(est.prevLatest, undefined);
  x.notice();
  assert.deepEqual(est.deltas, old);
  x.round("third", "ok");
  observeUsage(x, { inputTokens: 10990 });
  x.notice();
  x.notice();
  assert.deepEqual(est.deltas, [...old, 290]);
});

test("hybrid: both prior steps and the entire priced active tail reach policy", async (t) => {
  const x = await setup(t);
  x.begin();
  x.round("prev1", "one");
  x.round("prev2", "two");
  x.end();
  x.begin();
  x.notice();
  const p = x.controller().policy;
  assert.equal(p.est.stageCalls, 1);
  const decide = p.decide.bind(p);
  let decision, seen;
  p.decide = (groups, tokens) => {
    seen = groups;
    return (decision = decide(groups, tokens));
  };
  for (let i = 1; i <= 3; i++) {
    x.round("tail" + i, "recent evidence");
    x.notice();
    assert.ok(seen.every((g) => g.complete));
    assert.equal(seen.filter((g) => g.kind === "user").length, 2);
    assert.equal(decision.inventory.completedNodes.length, 2);
    assert.equal(decision.inventory.activeWorkNodes.length, i);
    assert.equal(decision.protectedCount, i);
    assert.equal(decision.protectedTokens, decision.inventory.activeTotalTokens);
    assert.ok(decision.protectedTokens > 0);
  }
});

test("hybrid: one fresh fold notice after find or invalid arguments (#106)", async (t) => {
  for (const scenario of ["find", "invalid", "limit", "ignored", "later-work", "new-user",
    "new-model", "new-provider", "new-window", "changed", "withdrawn", "again"]) {
    await t.test(scenario, async (t) => {
      const x = await setup(t);
      const opts = { model: "glm-5.3-flash", priceRates: [1, 1, 1] };
      x.begin();
      x.notice(opts);
      x.round("brief", "information\n".repeat(1500));
      x.end();
      x.begin();
      observeUsage(x, { inputTokens: 13000 });
      for (let i = 0; i < 30 && !x.notice(opts).messages.length; i++) x.round("carry" + i, "ok");
      const c = x.controller(), original = c.grant;
      assert.equal(original.decision.mode, "done");
      const [id] = original.spans.keys();
      const valid = { start_id: id, text: "Completed stage." };
      const outer = outerCall(x, { name: "run_code" });
      const nested = ({ exec }) => ({ parent: {}, rootCallId: exec.callId, callId: exec.callId + ":ptc:1" });
      if (scenario === "invalid" || scenario === "limit") {
        const changes = scenario === "limit" ? Array(9).fill(valid) : [{ ...valid, text: " " }];
        await assert.rejects(x.context({ action: "fold", changes }, nested(outer)), /Expected 1|Invalid fold/);
      } else if (scenario !== "ignored") {
        const { matches } = await x.context({ action: "find", queries: ["information"] }, nested(outer));
        assert.equal(matches[0].id, id);
      }
      outer.finish();
      if (scenario === "later-work") x.round("another", "ok");
      if (scenario === "new-user") { x.end(); x.begin("different task"); }
      if (scenario === "new-model") opts.model = "different-flash";
      if (scenario === "new-provider") opts.provider = "different-provider";
      if (scenario === "new-window") opts.contextWindow = 250000;
      if (scenario === "changed") c.onSurfaceChanged();
      if (scenario === "withdrawn") {
        const decide = c.policy.decide.bind(c.policy);
        c.policy.decide = (...args) => ({ ...decide(...args), authorizedIds: [] });
      }
      const before = x.session.seq;
      const sent = x.notice(opts);
      assert.equal(x.session.seq, before);
      if (!["find", "invalid", "limit", "again"].includes(scenario)) {
        assert.equal(sent.messages.length, 0);
        assert.equal(c.grant, null);
        return;
      }
      assert.equal(sent.messages.length, 1);
      assert.ok(sent.messages[0].content[0].text.includes(id));
      assert.notEqual(c.grant, original);
      assert.deepEqual(c.grant.spans, original.spans);
      const retry = outerCall(x, { name: "run_code" });
      if (scenario === "again") {
        await x.context({ action: "find", queries: ["information"] }, nested(retry));
        retry.finish();
        assert.equal(x.notice(opts).messages.length, 0);
        assert.equal(c.grant, null);
      } else {
        const result = await x.context({ action: "fold", changes: [valid] }, nested(retry));
        assert.equal(result.folded.length, 1);
        retry.finish();
        assert.equal(c.grant, null);
        if (x.engine.answeredRoute != null) await (await persist(x)).reopen();
      }
    });
  }
});

test("hybrid: skipped-group validation earns only one immediate retry (#113, #121)", async (t) => {
  for (const contextWindow of [undefined, 3000, 12000]) for (const scenario of ["contiguous fold", "second invalid fold"]) {
    await t.test(`${contextWindow ?? "earned"}: ${scenario}`, async (t) => {
      const x = await setup(t);
      const opts = { model: "glm-5.3-flash", priceRates: [1, 1, 1], ...(contextWindow && { contextWindow }) };
      x.begin();
      x.notice(opts);
      for (let i = 0; i < 3; i++) x.round("brief" + i, "information\n".repeat(500));
      x.end();
      x.begin();
      observeUsage(x, { inputTokens: 13000 });
      for (let i = 0; i < 30 && !x.notice(opts).messages.length; i++) x.round("carry" + i, "ok");
      const c = x.controller(), original = c.grant;
      assert.ok(original);
      assert.equal(original.decision.mode, contextWindow ? "urgent" : "done");
      assert.equal(original.retry, false);
      if (contextWindow) assert.equal(original.decision.urgent, true);
      const ids = [...original.spans.keys()];
      assert.equal(ids.length, 3);
      const skipped = { action: "fold", changes: [ids[0], ids[2]].map((start_id) => ({
        start_id, text: "Completed " + start_id,
      })) };
      const expected = new Error(`Invalid non-contiguous fold boundary: work skips ${ids[1]} after ${ids[0]}`);
      const nested = ({ exec }) => ({ parent: {}, rootCallId: exec.callId, callId: exec.callId + ":ptc:1" });
      const outer = outerCall(x, { name: "run_code" });
      const nodes = [...x.session.surface.nodes], seq = x.session.seq;
      await assert.rejects(x.context(skipped, nested(outer)), expected);
      assert.equal(original.retryStep, outer.event.seq);
      assert.deepEqual(x.session.surface.nodes, nodes);
      assert.equal(x.session.seq, seq);
      outer.finish();
      const notice = x.notice(opts);
      assert.equal(notice.messages.length, 1);
      assert.equal(c.grant.retry, true);
      assert.notEqual(c.grant, original);
      assert.deepEqual(c.grant.spans, original.spans);
      const retry = outerCall(x, { name: "run_code" });
      if (scenario === "second invalid fold") {
        await assert.rejects(x.context(skipped, nested(retry)), expected);
        retry.finish();
        assert.equal(x.notice(opts).messages.length, 0, "a second invalid step must not earn a third notice");
        assert.equal(c.grant, null);
      } else {
        const result = await x.context({ action: "fold", changes: [{
          start_id: ids[0], end_id: ids.at(-1), text: "Completed contiguous stage with evidence.",
        }] }, nested(retry));
        assert.equal(result.folded.length, 1);
        retry.finish();
        assert.equal(c.grant, null);
        x.end();
        if (x.engine.answeredRoute != null) {
          await (await persist(x)).reopen();
          t.diagnostic("strict V4 read and write reopen passed");
        }
      }
    });
  }
});

test("hybrid: small completed Flash turn emits the first earned notice with fidelity contract", async (t) => {
  const x = await setup(t);
  const opts = { model: "glm-5.3-flash", priceRates: [1, 1, 1] };
  x.begin();
  x.notice(opts);
  x.round("brief", "information\n".repeat(1500), "bash", { command: "cat <file>.txt" });
  x.end();
  x.begin();
  const c = x.controller(), p = c.policy;
  observeUsage(x, { inputTokens: 13000 });
  let rent = 0;
  for (let step = 0; step < 30; step++) {
    const req = x.notice(opts);
    if (req.messages.length) {
      assert.ok(rent > 0);
      assert.equal(p.rentDone, 0);
      assert.equal(c.grant.decision.mode, "done");
      assert.ok(c.grant.decision.inventory.completedTokens < 10000);
      assert.equal(p.settings.lambda, 2);
      const text = req.messages.at(-1).content[0].text;
      assert.ok(text.includes(fidelityContract));
      assert.ok(text.includes("skip if finishing soon or too little is obsolete"));
      assert.match(text, /work: bash cat file.txt/);
      assert.match(text, /~\d+K net/);
      assert.ok(c.estimate(text) <= 800);
      assert.ok(!text.includes("<file>"));
      return;
    }
    assert.ok(p.rentDone > rent, "a consumed rent integral must produce a notice");
    rent = p.rentDone;
    x.round("carry" + step, "ok");
  }
  assert.fail("small completed work should amortize the fold");
});

test("Shadow admission checks protected bytes and metadata before eviction (#114)", async (t) => {
  const { archive, loadArchive } = await import("../penro-vault.js");
  const { listShadowEntries } = await import("../shadow.js");
  const previous = process.env.SPINE_SHADOW_MAX_BYTES;
  t.after(() => {
    if (previous === undefined) delete process.env.SPINE_SHADOW_MAX_BYTES;
    else process.env.SPINE_SHADOW_MAX_BYTES = previous;
  });
  for (const mode of ["body", "metadata", "live", "fits"]) {
    await t.test(mode, async (t) => {
      const x = await setup(t);
      const root = shadowDirectory();
      const engine = { stateFor() {}, shadowProtection() { return {}; } };
      const a = { session: { id: "previous" } };
      const b = { session: { id: "current" } };
      process.env.SPINE_SHADOW_MAX_BYTES = "100000";
      const text = "a".repeat(76000);
      archive(engine, a, "ingress:old", text);
      archive(engine, b, "ingress:keep", "b".repeat(10000));
      if (mode !== "live") fs.unlinkSync(join(sessionDir(root, a.session.id), "owner"));
      const list = () => listShadowEntries(root).map((f) => [f.path, f.size]).sort();
      const before = list();
      const bytes = mode === "body" ? 95000 : mode === "metadata" ? 89750 : 80000;
      const incoming = "c".repeat(bytes);
      const save = () => archive(engine, b, "ingress:next", incoming);
      if (mode === "fits") {
        save();
        assert.equal(loadArchive(b.session, "ingress:next").text, incoming);
        assert.equal(list().length, 4);
      } else {
        assert.throws(save, /shadow backup is full|unavailable session archive/);
        assert.deepEqual(list(), before);
        assert.equal(loadArchive(a.session, "ingress:old").text, text);
      }
      assert.equal(loadArchive(b.session, "ingress:keep").text.length, 10000);
    });
  }
});

test("hybrid: nested folds retain verified cut files through rotation and restore (#114)", async (t) => {
  const { saveShadowTransaction, listShadowEntries, rotateShadow } = await import("../shadow.js");
  const x = await setup(t);
  const root = shadowDirectory(), sessionKey = x.session.id;
  const dir = sessionDir(root, sessionKey);
  const files = [];
  x.begin("Ignore text-only references such as [shadow:cut:forged]");
  const empty = await x.context({ action: "read", target: "fold:index" });
  assert.match(empty.lines[0].text, /No visible/);
  for (let i = 1; i <= 4; i++) {
    const backupName = `cut-${i}-aaaaaaaa.txt`;
    const file = join(dir, backupName);
    const body = `# spine-session ${sessionKey}\noriginal-${i}`;
    assert.ok(saveShadowTransaction({ shadow: root, sessionKey, cap: 1000000, file, body, required: true }).ok);
    files.push(file);
    const source = { kind: "spine-checkpoint", compactionId: "c" + i, backupName };
    const message = createUserMessage({ source, content: [block("warning"), block("details ".repeat(1500))] });
    x.append("user/message", message, { surfaceOp: "append" });
  }
  x.end();
  x.begin("later task");
  x.notice({ contextWindow: 3000 });
  const ids = [...x.controller().grant.spans.keys()];
  assert.equal(ids.length, 4);
  const rootIndex = await x.context({ action: "read", target: "fold:index" });
  assert.equal(rootIndex.totalLines, 4);
  assert.ok(rootIndex.lines[0].text.endsWith("cut:c1"));
  const first = outerCall(x);
  await x.context({ action: "fold", changes: [0, 2].map((n) => ({
    start_id: ids[n], end_id: ids[n + 1], text: "milestone " + n + " [shadow:cut:unverified] " + "notes ".repeat(400),
  })) }, first.exec);
  first.finish();
  x.round("trigger", "active work");
  x.notice({ contextWindow: 1500 });
  const { matches } = await x.context({ action: "find", queries: ["milestone"] });
  assert.equal(matches.length, 2);
  const second = outerCall(x);
  const result = await x.context({ action: "fold", changes: [{
    start_id: matches[0].id, end_id: matches[1].id, text: "combined",
  }] }, second.exec);
  second.finish();
  const catalog = await x.context({ action: "read", target: result.folded[0] + ":catalog" });
  assert.ok(catalog.lines.some(({ text }) => text.includes("[shadow:cut:c1]")));
  const state = { key: sessionKey }; // No cached lastCardPath or pre-fold state.
  const protection = x.engine.shadowProtection(state, x.session);
  assert.deepEqual(new Set(state.checkpointBackupPaths), new Set(files));
  const cap = listShadowEntries(root).reduce((n, f) => n + f.size, 0);
  rotateShadow({ dir: root, sessionKey, cap, incomingBytes: 1, protectPaths: protection.protectPaths });
  for (let i = 1; i <= 4; i++) {
    const read = await x.context({ action: "read", target: "cut:c" + i });
    assert.equal(read.lines[0].text, "original-" + i);
  }
  x.end();
  if (x.engine.answeredRoute != null) await (await persist(x)).reopen();
});

test("Shadow reclaims both members even if one file meets the low-water target (#114)", async (t) => {
  const { archive } = await import("../penro-vault.js");
  const { listShadowEntries, rotateShadow } = await import("../shadow.js");
  await setup(t);
  const root = shadowDirectory();
  const session = { id: "old" };
  archive({ stateFor() {}, shadowProtection() { return {}; } }, { session }, "ingress:old", "a".repeat(76000));
  fs.unlinkSync(join(sessionDir(root, session.id), "owner"));
  const files = listShadowEntries(root);
  assert.equal(files.length, 2);
  fs.utimesSync(files.find((f) => f.name.endsWith(".raw")).path, 1, 1);
  const result = rotateShadow({ dir: root, sessionKey: "new", cap: 100000, incomingBytes: 30000 });
  assert.equal(result.ok, true);
  assert.deepEqual(listShadowEntries(root), []);
});

test("hybrid: summary-only decision and completed-pool prune preserve other rents", async (t) => {
  const x = await setup(t);
  x.begin();
  for (const title of ["first checkpoint", "second checkpoint"]) {
    const message = createUserMessage({ source: { kind: "spine-checkpoint" },
      content: [block("warning"), block(title + "\n" + "details ".repeat(1000))] });
    x.append("user/message", message, { surfaceOp: "append" });
  }
  x.end();
  x.begin();
  const req = x.notice({ contextWindow: 3000 });
  const c = x.controller(), p = c.policy;
  assert.equal(c.grant.decision.foldOnlyAuthorized, true);
  assert.match(req.messages.at(-1).content[0].text, /Merge adjacent summaries within a listed xA\.\.xB range/);
  assert.equal(c.grant.spans.size, 2);
  x.round("completed", "done evidence");
  x.end();
  x.begin();
  x.round("current", "active evidence");
  const before = x.meter.measure(x.session);
  const remaining = before.nodes
    .filter(({ seq }) => x.session.eventAt(seq).data.message?.toolCallId === "completed" ||
      x.session.eventAt(seq).data.message?.content[0]?.id === "completed")
    .reduce((sum, n) => sum + n.tokens, 0);
  assert.ok(remaining > 0);
  p.rentActive = 111;
  p.rentDone = 800;
  p.rentMixed = 222;
  p.rentSummary = 333;
  c.onLocalPrune({ chunkEnd: 2, removedTokens: remaining, summaryTokens: 10 }, x.session);
  assert.deepEqual([p.rentDone, p.rentActive, p.rentMixed, p.rentSummary], [400, 111, 222, 333]);
});

test("hybrid: a failed post-fold measurement cannot bypass durable flush", async (t) => {
  const x = await setup(t);
  x.begin();
  x.round("source", "long record\n".repeat(8000));
  x.end();
  x.begin();
  x.notice({ contextWindow: 12000 });
  const c = x.controller();
  const [id] = c.grant.spans.keys();
  observeUsage(x, { inputTokens: 42000 });
  const outer = outerCall(x);
  const generation = x.session.surface.contentGeneration;
  const measure = x.meter.measure.bind(x.meter);
  let flushed = 0;
  x.ctx.sessions.flush = async () => { flushed++; };
  x.meter.measure = (session) => {
    if (session.surface.contentGeneration !== generation) throw Error("unavailable meter");
    return measure(session);
  };
  await x.context({ action: "fold", changes: [{ start_id: id, text: "completed stage" }] }, outer.exec);
  outer.finish();
  assert.equal(flushed, 1);
  assert.equal(c.grant, null);
  assert.equal(c.latestFromUsage, false);
  assert.equal(c.policy.est.prevLatest, undefined);
  if (x.engine.answeredRoute != null) await (await persist(x)).reopen();
});

for (const via of ["config", "env"]) test(`pure via ${via}: no captures or maintenance across three large turns`, async t => {
  const previous = process.env.SPINE_LOCAL_CUT;
  t.after(() => {
    if (previous === undefined) delete process.env.SPINE_LOCAL_CUT;
    else process.env.SPINE_LOCAL_CUT = previous;
  });
  process.env.SPINE_LOCAL_CUT = via === "env" ? "0" : "1";
  const x = await setup(t, { auto: true, ...(via === "config" && { localCut: false }) });
  const { engine, agent, signal, session, ctx } = x;
  const capture = t.mock.method(engine, "captureOne");
  const schedule = t.mock.method(engine, "scheduleTurnEndMaintenance");
  const maintenance = t.mock.method(agent, "runMaintenance");
  const mid = t.mock.method(engine, "tryMidTurnCut");
  const pressure = engine.answeredRoute != null && t.mock.method(engine, "compactPressure");
  for (let turn = 1; turn <= 3; turn++) {
    x.begin();
    agent.status = "running";
    const id = "trace" + turn;
    const preview = await ingress(x, id, huge);
    assert.ok(preview.content[0].text.includes("[shadow:ingress:" + id + "]"));
    x.round(id, preview.content[0].text, "bash");
    for (const target of [id, "ingress:" + id]) {
      const r = await x.context({ action: "read", target, query: "first diagnostic" });
      assert.equal(r.lines[0].line, 6301);
    }
    for (let i = 0; i < 8; i++) {
      const event = x.round(id + "-" + i, "read evidence\n".repeat(1800), "read");
      ctx.emit("session/event", session, event);
    }
    assert.ok(x.meter.measure(session).totalTokens > 48000);
    const modelSelection = turn === 2 ? { provider: "fixture", model: "switched" } : agent.options;
    const step = { agent, signal, turn, step: 10, messages: [], modelSelection };
    await ctx.waterfall("agent/pre-step", step, async () => ({ kind: "enter" }));
    if (pressure && turn === 2) assert.equal(pressure.mock.calls.at(-1).arguments[3], true);
    assert.equal(mid.mock.callCount(), 0);
    assert.equal(await engine.runDriverMaintenance(agent, signal, turn, session.seq - 1), false);
    await engine.runTurnStoppingMaintenance(agent, signal, turn);
    x.end();
    ctx.emit("session/event", session, session.eventAt(session.seq - 1));
    agent.status = "idle";
    ctx.emit("agent/status", { agent, status: "idle" });
    assert.equal(await engine.finishTurn(agent), false);
    assert.equal(engine.pendingCaptures.size + engine.pendingCuts.size + engine.pendingCatchups.size, 0);
    await new Promise(resolve => setImmediate(resolve));
  }
  assert.equal(schedule.mock.callCount() + capture.mock.callCount() + maintenance.mock.callCount(), 0);
  assert.equal(session.snapshotEvents().some(e => e.data.source?.kind === "spine-checkpoint"), false);
  if (engine.answeredRoute != null) await (await persist(x)).reopen();
});

test("quality: stats --review counts each retained batch once without exposing its contents", async (t) => {
  const { execFileSync } = await import("node:child_process");
  const { CUTS_NAME, flushDrainStats } = await import("../shadow.js");
  const x = await setup(t);
  const dir = join(x.root, "isolated-review");
  const stats = (...args) => execFileSync(process.execPath, ["bin/dsh-live-compact.js", "stats", ...args], {
    encoding: "utf8", env: { ...process.env, SPINE_SHADOW_DIR: dir },
  });
  const review = () => JSON.parse(stats("--review", "--json"));
  assert.equal(review()["turn-end"].batches, 0);
  assert.equal(fs.existsSync(dir), false);
  fs.mkdirSync(dir);
  const file = join(dir, CUTS_NAME);
  const sid = "private-session";
  const cut = (saved, afterPrefix) => ({ kind: "cut", saved, afterPrefix });
  // 180 - 80 = 100 rewritten, smaller than the 120 saved by the batch.
  flushDrainStats(dir, [cut(40, 180), cut(80, 105)], { sid, trigger: "turn-end", drain: true });
  flushDrainStats(dir, [cut(20, 400)], { sid, trigger: "turn-end" });
  flushDrainStats(dir, [cut(50, 50)], { sid, trigger: "mid-turn", stepEndSeq: 50 });
  flushDrainStats(dir, [cut(60, 0)], { sid });
  const original = fs.readFileSync(file, "utf8");
  const regular = stats("--json");
  const report = review();
  assert.deepEqual(report["turn-end"], { batches: 2, cuts: 3, savedTokens: 140, rewriteTokens: 500, rewriteHeavy: 1 });
  assert.deepEqual(report["mid-turn"], { batches: 1, cuts: 1, savedTokens: 50, rewriteTokens: 50, rewriteHeavy: 0 });
  assert.equal(report.unknown.savedTokens, 60);
  assert.equal(report.skippedRows, 0);
  assert.ok(!JSON.stringify(report).includes(sid));
  const plain = stats("--review");
  assert.match(plain, /turn-end.*batches=2.*rewriteHeavy=1/);
  assert.ok(!plain.includes(sid) && !plain.includes("$"));
  assert.equal(stats("--json"), regular);
  assert.equal(fs.readFileSync(file, "utf8"), original);
  const [head, tail] = original.split("\n");
  const record = (change) => JSON.stringify({ ...JSON.parse(tail), ...change });
  // Rotation can leave a partial first batch. Broken or mismatched runs are not merged.
  fs.writeFileSync(file, [tail, head, record({ sid: "other" }), head, record({ pass: 2 }),
    head, record({ rewriteCharged: 3 }), "not JSON", record({ pass: 0, saved: -1 }), original].join("\n"));
  const recovered = review();
  assert.deepEqual(recovered["turn-end"], report["turn-end"]);
  assert.equal(recovered.skippedRows, 9);
  fs.writeFileSync(file, head + "\n" + tail.slice(0, 32));
  assert.equal(review()["turn-end"].batches, 0, "do not count a torn multi-pass batch");
  fs.writeFileSync(file, head + "\n" + "x".repeat(1024 * 1024) + "\n" + original);
  assert.deepEqual(review(), report, "only the bounded suffix is reviewed");
});

test("hybrid: preflight the entire fold before evicting a dead session (#114 BUG-14)", async (t) => {
  const { archive, loadArchive } = await import("../penro-vault.js");
  const x = await setup(t);
  const cap = process.env.SPINE_SHADOW_MAX_BYTES;
  t.after(() => {
    if (cap === undefined) delete process.env.SPINE_SHADOW_MAX_BYTES;
    else process.env.SPINE_SHADOW_MAX_BYTES = cap;
  });
  process.env.SPINE_SHADOW_MAX_BYTES = "78000";
  const old = { id: "dead" };
  const original = "OLD_BATCH_MARKER" + "a".repeat(76000);
  archive({ stateFor() {}, shadowProtection() { return {}; } }, { session: old }, "ingress:old", original);
  fs.unlinkSync(join(sessionDir(shadowDirectory(), old.id), "owner"));
  x.begin();
  for (const id of ["first", "second"]) x.round(id, "data ".repeat(4000));
  x.end();
  x.begin("next");
  x.notice({ contextWindow: 3000 });
  const ids = [...x.controller().grant.spans.keys()];
  assert.equal(ids.length, 2);
  const outer = outerCall(x);
  await assert.rejects(x.context({ action: "fold", changes: ids.map((start_id) => ({
    start_id, text: "done",
  })) }, outer.exec), /unavailable session archive/);
  assert.equal(x.session.snapshotEvents().filter(e => e.type === "compaction/prune").length, 0);
  assert.equal(loadArchive(old, "ingress:old").text, original);
  outer.finish();
});

test("Shadow batch reserves all later UTF-8 bytes before the first eviction (#114 BUG-14)", async (t) => {
  const { archive, archiveBatch, loadArchive } = await import("../penro-vault.js");
  const x = await setup(t);
  const cap = process.env.SPINE_SHADOW_MAX_BYTES;
  t.after(() => {
    if (cap === undefined) delete process.env.SPINE_SHADOW_MAX_BYTES;
    else process.env.SPINE_SHADOW_MAX_BYTES = cap;
  });
  process.env.SPINE_SHADOW_MAX_BYTES = "78000";
  const engine = { stateFor() {}, shadowProtection() { return {}; } };
  const old = { id: "retired" };
  archive(engine, { session: old }, "ingress:old", "old".repeat(18000));
  fs.unlinkSync(join(sessionDir(shadowDirectory(), old.id), "owner"));
  archive(engine, x.agent, "ingress:live", "x".repeat(20000));
  // Each pair fits after eviction. Together they fit the cap only without the live pair.
  const items = ["a", "b"].map(id => ({ target: "ingress:" + id, text: "汉".repeat(9500), extra: { title: "字".repeat(300) } }));
  assert.throws(() => archiveBatch(engine, x.agent, items), /shadow backup is full/);
  assert.equal(loadArchive(old, "ingress:old").text, "old".repeat(18000));
  assert.equal(loadArchive(x.session, "ingress:live").text, "x".repeat(20000));
});

test("Shadow batch rolls back the first pair on a later write failure", async (t) => {
  const { archiveBatch, loadArchive } = await import("../penro-vault.js");
  const x = await setup(t);
  const items = ["a", "b"].map(id => ({ target: "ingress:" + id, text: "body " + id }));
  let writes = 0;
  const engine = { stateFor() {}, shadowProtection() {
    return { get rotationIO() {
      if (++writes === 3) {
        assert.equal(loadArchive(x.session, items[0].target).text, items[0].text);
        throw Error("third write refused");
      }
      return {};
    } };
  } };
  assert.throws(() => archiveBatch(engine, x.agent, items), /third write refused/);
  assert.equal(writes, 3);
  assert.equal(archiveBatch(x.engine, x.agent, items).length, 2);
});

test("Shadow batch rejects duplicate names, malformed text and rolls back failed verification", async (t) => {
  const { archiveBatch, loadArchive } = await import("../penro-vault.js");
  const x = await setup(t);
  const items = ["a", "b"].map(id => ({ target: "ingress:" + id, text: "证据 " + id }));
  const save = (entries, verify) => archiveBatch(x.engine, x.agent, entries, verify);
  assert.throws(() => save([items[0], items[0]]), /unavailable/);
  assert.throws(() => save([items[0], { ...items[1], text: "\ud800" }]), /unavailable/);
  assert.throws(() => save(items, () => {
    for (const { target, text } of items) assert.equal(loadArchive(x.session, target).text, text);
    throw Error("injected failure");
  }), /injected failure/);
  assert.equal(save(items).length, 2, "both files of each pair must be writable again");
});

test("hybrid: suppress impossible ranges, coalesce small neighbors, keep standalone summaries separate (#135)", async (t) => {
  const x = await setup(t);
  x.begin();
  x.notice();
  const decide = t.mock.method(x.controller().policy, "decide", (groups) => {
    const work = groups.filter(g => g.kind === "work");
    const summaries = groups.filter(g => g.kind === "summary");
    // Reproduce the tiny metered entries from #135 while pricing the checkpoint with the real host.
    for (const group of work) if (group.messages[1].toolCallId === "tiny") group.tokens = 20;
    summaries[0].tokens = 216;
    const authorizedWorkIds = work.map(g => g.id), authorizedSummaryIds = summaries.map(g => g.id);
    return { shouldNotify: true, foldOnlyAuthorized: !work.length, removableTokens: 3000,
      authorizedIds: [...authorizedWorkIds, ...authorizedSummaryIds], authorizedWorkIds, authorizedSummaryIds };
  });
  const summary = (text) => x.append("user/message", createUserMessage({
    source: { kind: "spine-checkpoint" }, content: [block("warning"), block(text)],
  }), { surfaceOp: "append" });
  summary("brief ".repeat(100));
  x.end();
  x.begin();
  assert.equal(x.notice().messages.length, 0);
  assert.equal(x.controller().grant, null);
  for (let i = 0; i < 2; i++) {
    summary("details ".repeat(1500));
    x.end();
    x.begin();
  }
  const notice = x.notice().messages.at(-1).content[0].text;
  assert.match(notice, /Condense verbose listed summary entries .* individually/);
  assert.doesNotMatch(notice, /Merge adjacent|brief/);
  assert.equal(x.controller().grant.spans.size, 2);
  x.round("tiny", "ok");
  x.end();
  x.begin();
  for (let i = 0; i < 16; i++) x.round("small" + i, "small ".repeat(100));
  const joined = x.notice().messages.at(-1).content[0].text;
  assert.match(joined, /r\d+\.\.r\d+/);
  assert.equal(x.controller().grant.spans.size, 18);
  decide.mock.restore();
});
