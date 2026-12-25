// Derived from Penro Loop v1.1.0 by Xiangjin Xie (muzhi-xie/penro-loop).
// Apache-2.0, see NOTICE and LICENSE-PENRO. Adapted for DSH Live Compact.
import fs from "node:fs";
import { createHash } from "node:crypto";
import { join } from "node:path";
import {
  sessionDir,
  shadowDirectory,
  shadowMaxBytes,
  saveShadowTransaction,
  directoryIdentity,
  tightenShadow,
  shadowFileIdentity,
  withShadowRoot,
  ensureShadowDir,
} from "./shadow.js";
import { readRawToolResult } from "./raw.js";
import { archiveTarget, validArchiveId, validId } from "./penro-ids.js";

const digest = (value) => createHash("sha256").update(value).digest("hex");
export { validId };
const denied = () => {
  throw Error("Unknown or unavailable session archive");
};
const READ_TARGET_GUIDE =
  "Valid read targets: 'fold:index', 'fold:<foldId>' (optional ':catalog' or '#L<start>-L<end>'/'#S<seq>'), 'cut:<compactionId>', 'ingress:<key>', or a tool call ID. The x*/r* IDs returned by find are range IDs for fold/replace start_id/end_id, not read targets.";
const invalidReadTarget = (target) => {
  throw Error(`Invalid read target ${JSON.stringify(target)}. ${READ_TARGET_GUIDE}`);
};
const findRangeTarget = (id) => {
  throw Error(`${JSON.stringify(id)} is a find range ID, not a read target. Use it only as fold/replace start_id or end_id; to read archived content call action='read' with target='fold:index' first, then fold:<foldId>, cut:<compactionId>, ingress:<key>, or a tool call ID.`);
};

function location(session, target) {
  const sid = session.id;
  if (!validId(sid)) denied();
  const root = shadowDirectory();
  const dir = sessionDir(root, sid);
  const [kind, id] = target.split(":");
  if (!validArchiveId(kind, id)) denied();
  const name =
    kind === "ingress"
      ? "ingress-" + digest(JSON.stringify([sid, id]))
      : kind === "fold" && /^[a-f0-9-]{36}$/.test(id)
        ? "fold-" + id
        : denied();
  return {
    root,
    dir,
    sid,
    file: join(dir, name + (kind === "fold" ? ".txt" : ".raw")),
    meta: join(dir, name + ".json"),
  };
}

// Build the first level from the current surface. Never discover archive IDs
// by scanning Shadow or by following strings in user/tool content.
function visibleIndex(session) {
  const rows = [];
  for (const seq of session.surface.nodes) {
    const event = session.eventAt(seq);
    if (event?.type !== "user/message") continue;
    const { source, content } = event.data;
    let target;
    if (source?.kind === "spine-fold" && /^[a-f0-9-]{36}$/.test(source.foldId))
      target = `fold:${source.foldId}:catalog`;
    else if (source?.kind === "spine-checkpoint" && validId(source.compactionId) &&
        /^cut-[0-9]+-[a-f0-9]{8}[.]txt$/.test(source.backupName))
      target = "cut:" + source.compactionId;
    else continue;
    const title = (content?.[1]?.text ?? "").slice(0, 96).replace(/[<>→]/g, " ").replace(/\s+/g, " ").trim();
    rows.push(`x${String(seq).padStart(6, "0")} ${title.toWellFormed()} → ${target}`);
  }
  return rows.join("\n") || "No visible Live Compact checkpoints.";
}

function readPrivate(root, dir, path) {
  for (const folder of [root, dir]) {
    if (!fs.lstatSync(folder).isDirectory()) denied();
    tightenShadow(folder, "dir");
  }
  const parent = directoryIdentity(dir);
  const entry = fs.lstatSync(path);
  if (!entry.isFile() || entry.nlink !== 1 || entry.size > shadowMaxBytes()) denied();
  tightenShadow(path, "file");
  const fd = fs.openSync(
    path,
    fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW || 0) | (fs.constants.O_NONBLOCK || 0),
  );
  try {
    const identity = shadowFileIdentity(path, fd);
    if (!identity || !parent || directoryIdentity(dir) !== parent) denied();
    const text = fs.readFileSync(fd, "utf8");
    if (directoryIdentity(dir) !== parent || shadowFileIdentity(path, fd) !== identity) denied();
    return text;
  } finally {
    fs.closeSync(fd);
  }
}

// The metadata is the commit record. Both immutable files share the root
// rotation lock and the same ACL and byte ledger as conventional backups.
export function archive(engine, agent, target, text, extra = {}) {
  return archiveBatch(engine, agent, [{ target, text, extra }])[0];
}

export function archiveBatch(engine, agent, items, verify) {
  const cap = shadowMaxBytes();
  const writes = new Map();
  let remaining = 0;
  const destinations = items.map(({ target, text, extra }) => {
    const { root, dir, sid, file, meta } = location(agent.session, target);
    if (typeof text !== "string" || !text.isWellFormed() || writes.has(file) || writes.has(meta)) denied();
    const bytes = Buffer.byteLength(text);
    const record = JSON.stringify({ ...extra, sid, target, sha256: digest(text), bytes });
    const metaBytes = Buffer.byteLength(record);
    remaining += bytes + metaBytes;
    if (remaining > cap) denied();
    writes.set(file, { body: text, bytes });
    writes.set(meta, { body: record, bytes: metaBytes });
    return { root, dir, sid, file, meta };
  });
  if (!destinations.length) return [];
  const { root, dir, sid } = destinations[0];
  const protection = engine.shadowProtection(engine.stateFor(agent), agent.session);
  ensureShadowDir(root);
  ensureShadowDir(dir);
  return withShadowRoot(root, () => {
    // Check every immutable name (including dangling symlinks) before rotation.
    for (const path of writes.keys()) {
      if (fs.lstatSync(path, { throwIfNoEntry: false }))
        throw Object.assign(Error("Unknown or unavailable session archive"), { code: "EEXIST" });
    }
    const created = [];
    try {
      for (const [file, { body, bytes }] of writes) {
        remaining -= bytes;
        const result = saveShadowTransaction({
          ...protection, shadow: root, sessionKey: sid, file, body, reserveBytes: remaining, required: true, cap,
        });
        if (!result.ok) denied();
        const identity = shadowFileIdentity(file);
        if (!identity) denied();
        created.push({ file, identity });
      }
      verify?.();
      return destinations.map(({ file, meta }) => ({ file, meta }));
    } catch (error) {
      for (const { file, identity } of created.reverse()) {
        try {
          if (shadowFileIdentity(file) === identity) fs.unlinkSync(file);
        } catch { /* Continue cleaning up the other owned files. */ }
      }
      throw error;
    }
  });
}

// Expose only the proven event to the normal pager, never the source session
// or any part of its log after the fork. This marker is not a tool argument.
const inheritedEvent = Symbol("inherited event");

export function loadArchive(session, target) {
  const { root, dir, sid, file, meta } = location(session, target);
  const record = JSON.parse(readPrivate(root, dir, meta));
  if (record.sid !== sid || record.target !== target) denied();
  const event = session[inheritedEvent];
  if (event && target.startsWith("ingress:")) {
    const message = event.data.message;
    const preview = message.content.filter((b) => b.type === "text").map((b) => b.text).join("\n");
    // Older, unbound ingress files cannot prove which repeated call they belong to.
    if (!Number.isSafeInteger(record.resultFrom) || record.resultFrom < 0 || record.resultFrom > event.seq ||
        record.previewSha256 !== digest(preview)) denied();
  }
  const text = readPrivate(root, dir, file);
  if (record.bytes !== Buffer.byteLength(text) || record.sha256 !== digest(text)) denied();
  return { record, text };
}

function lookup(session, target, resultSeq) {
  const match = /^(?:(ingress|cut|fold):)?([^:]+)(:catalog)?$/.exec(target);
  if (!match) invalidReadTarget(target);
  if (!validId(session.id)) denied();
  const [, kind, id, catalog] = match;
  if (kind === undefined && /^[xr]\d+$/.test(id)) findRangeTarget(id);
  if (!validArchiveId(kind ?? "ingress", id)) invalidReadTarget(target);
  if (catalog && kind !== "fold") invalidReadTarget(target);
  if (kind === "fold" && id === "index") {
    if (catalog) invalidReadTarget(target);
    return visibleIndex(session);
  }
  if (kind === "fold" && !/^[a-f0-9-]{36}$/.test(id)) {
    throw Error(`Invalid fold archive ID ${JSON.stringify(id)}: use target='fold:index' to list current checkpoints, then 'fold:<foldId>' or 'fold:<foldId>:catalog'.`);
  }
  if (kind === "ingress" || kind === "fold") {
    const data = loadArchive(session, kind + ":" + id);
    return catalog ? data.record.catalog : data.text;
  }
  const root = shadowDirectory(),
    dir = sessionDir(root, session.id);
  const events = session.snapshotEvents();
  if (kind === "cut") {
    const source = events.find(
      (e) =>
        e.type === "user/message" &&
        e.data.source?.kind === "spine-checkpoint" &&
        e.data.source.compactionId === id,
    )?.data.source;
    if (!/^cut-\d+-[a-f0-9]{8}\.txt$/.test(source?.backupName)) denied();
    const body = readPrivate(root, dir, join(dir, source.backupName));
    const header = "# spine-session " + session.id + "\n";
    if (!body.startsWith(header)) denied();
    return body.slice(header.length);
  }
  const matches = events.filter((e) => e.type === "tool/result" && e.data.message.toolCallId === id);
  if (matches.length > 1 && resultSeq === undefined) {
    const targets = matches.slice(-8).map((e) => `${id}#S${e.seq}`);
    throw Error(`Ambiguous tool call ID; select a result by sequence: ${targets.join(", ")}`);
  }
  const event = resultSeq === undefined ? matches[0] : matches.find((e) => e.seq === resultSeq);
  if (!event) {
    throw Error(`Unknown read target ${JSON.stringify(target)}: no such tool call ID in this session. ${READ_TARGET_GUIDE}`);
  }
  const original = event.data.message.content
    .filter((b) => b.type === "text")
    .map((b) => b.text)
    .join("\n");
  const ingress = "ingress:" + id;
  if (fs.existsSync(location(session, ingress).meta)) {
    const { record, text } = loadArchive(session, ingress);
    // Old records had no preview binding. Never guess between repeated IDs.
    if (record.previewSha256 === undefined) {
      if (matches.length === 1) return text;
    } else if (
      matches.find((e) => e.seq >= record.resultFrom) === event &&
      record.previewSha256 === digest(original)
    ) return text;
  }
  // A raw file is immutable per ID. A second result may only have its own
  // visible session text; never substitute another step's raw or a pruned event.
  if (matches.length > 1 && session.surface.nodes.includes(event.seq)) return original;
  if (!fs.lstatSync(root).isDirectory() || !fs.lstatSync(dir).isDirectory()) denied();
  const expectedDirIdentity = directoryIdentity(dir);
  if (!expectedDirIdentity) denied();
  // On a cold Windows reader our first directory ACL setup changes ctime.
  // Do that before the guarded read takes its snapshot, keeping the original
  // directory identity and all normal file and change checks.
  if (process.platform === "win32") tightenShadow(dir, "dir");
  const raw = readRawToolResult({
    dir,
    toolCallId: id,
    expectedDirIdentity,
    includeText: true,
  });
  if (!raw.ok || raw.text !== original) denied();
  if (session[inheritedEvent] && original.includes(`[shadow:${ingress}]\n[Live Compact ingress preview:`)) denied();
  return raw.text;
}

export function readArchive(session, args, estimate, origin) {
  if (origin) {
    if (origin.target !== args.target) denied();
    const { id, event } = origin;
    session = { id, [inheritedEvent]: event, snapshotEvents: () => [event] };
  }
  const { target, query, limit = 160, column = 0 } = args;
  if (
    typeof target !== "string" ||
    target.length > 300 ||
    (query !== undefined && (typeof query !== "string" || query.length > 512))
  )
    denied();
  const { key, resultSeq, first, last } = archiveTarget(target) ?? {};
  const offset = args.offset ?? Number(first ?? 1);
  if (!key || ![offset, limit, column].every(Number.isSafeInteger) || offset < 1 || limit < 1 || column < 0)
    denied();
  const lines = lookup(session, key, resultSeq).split("\n");
  const end = Math.min(lines.length, Number(last ?? first ?? lines.length));
  if (offset > end || (first && offset < Number(first))) denied();
  const result = { target, totalLines: lines.length, offset, nextOffset: null, lines: [] };
  const fits = () => estimate(JSON.stringify(result)) <= 3900;
  for (let i = offset - 1; i < end; i++) {
    if (query && !lines[i].includes(query)) continue;
    if (result.lines.length >= Math.min(500, limit)) {
      result.nextOffset = i + 1;
      break;
    }
    const start = i === offset - 1 ? column : 0;
    const row = { line: i + 1, text: lines[i].slice(start, start + 16000) };
    result.lines.push(row);
    if (start + row.text.length < lines[i].length || !fits()) {
      result.nextOffset = i + 1;
      if (result.lines.length > 1) {
        result.lines.pop();
        break;
      }
      while (!fits() && row.text.length) row.text = row.text.slice(0, Math.floor(row.text.length / 2));
      if (!row.text.isWellFormed()) row.text = row.text.slice(0, -1);
      if (!row.text) denied();
      result.nextColumn = start + row.text.length;
      break;
    }
  }
  return result;
}
