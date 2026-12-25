// Derived from Penro Loop v1.2.0 by Xiangjin Xie (muzhi-xie/penro-loop).
// Apache-2.0, see NOTICE and LICENSE-PENRO. Adapted for DSH Live Compact.
import { hybridSettings } from "./settings.js";
import { MAX_FOLD_CHANGES, PenroSessionController } from "./penro-fold.js";
import { changeControls, controlStatus } from "./penro-controls.js";
import { registerLiveCompactDock } from "./penro-dock.js";
import { offload } from "./penro-ingress.js";

const registries = new WeakMap(),
  streams = new WeakMap();
const original = (value) => value?.[Symbol.for("cordis.original")] ?? value;
const string = { type: "string" },
  integer = { type: "integer" };
const idDescription = "Completed group/range ID returned by find (x* or r*, e.g. r001234) or a range ID from the <live_compact_notice>.";
const parameters = {
  type: "object",
  required: ["action"],
  additionalProperties: false,
  properties: {
    action: {
      type: "string",
      enum: ["read", "find", "fold", "replace"],
      description: "read: inspect archived lines; find: locate completed groups; fold/replace: rewrite completed ranges into a summary (or delete with text:null).",
    },
    target: {
      type: "string",
      description: "action='read' only. 'fold:index' lists current checkpoints; 'fold:<foldId>' reads an archive, ':catalog' its stage directory, and '#L<a>-L<b>' / '#S<seq>' select lines or a repeated result. Also accepts 'cut:<compactionId>', 'ingress:<key>', or a bare tool call ID. The x*/r* IDs returned by find are fold/replace range IDs, NOT read targets.",
    },
    offset: { ...integer, description: "read only: 1-based first line to return (default 1)." },
    limit: { ...integer, description: "read only: maximum lines to return (default 160)." },
    query: { ...string, description: "read only: return only lines containing this literal substring." },
    column: { ...integer, description: "read only: starting column offset for long lines; pass nextColumn from the previous read." },
    queries: {
      type: "array",
      items: { ...string, description: "Literal substring to search for (max 512 characters)." },
      minItems: 1,
      maxItems: 8,
      description: "action='find' only: 1–8 literal queries over completed non-user context groups. Returns matches with x*/r* range IDs for fold/replace start_id/end_id, not read targets.",
    },
    changes: {
      type: "array",
      minItems: 1,
      maxItems: MAX_FOLD_CHANGES,
      description: `action='fold' or 'replace': 1–${MAX_FOLD_CHANGES} completed ranges to rewrite. start_id/end_id come from find results or the <live_compact_notice> (honor ranges listed there when provided).`,
      items: {
        type: "object",
        required: ["start_id", "text"],
        additionalProperties: false,
        properties: {
          start_id: { ...string, description: idDescription },
          end_id: { ...string, description: "Optional inclusive last ID from the same find result/notice; defaults to start_id." },
          text: {
            anyOf: [{ type: "string", minLength: 1 }, { type: "null" }],
            description: "Replacement summary for the span; null archives and deletes the span.",
          },
          correction: { type: "boolean", description: "Experimental only. Append a factual correction to one summary at the tail." },
          override: { type: "boolean", description: "Experimental only. Allow a non-shrinking in-place rewrite of a summary." },
        },
      },
    },
  },
};

export function owns(engine, agent) {
  if (!agent?.session?.id || engine.disposed || engine.standDown()) return false;
  // In 0.3 the Agent's scope can see the global provider while its preset
  // owns a separate service. Follow the Agent's bound revision across HMR.
  const ctx = agent.ctx;
  const active = typeof ctx?.get === "function"
    ? ctx.get("agentPresets")?.serviceFor?.(agent, "compaction") ?? ctx.get("compaction")
    : ctx?.compaction;
  return original(active) === original(engine);
}

function register(tools, engines, pairing) {
  function owner(agent) {
    for (const engine of engines) if (owns(engine, agent)) return engine;
  }
  const unregister = tools.register({
    name: "live_compact_context",
    host: "independent",
    description:
      `Live Compact history tool. Call alone, ONLY when a <live_compact_notice> is present (except a single experimental append-only factual correction). ` +
      `action='read': read exact archived lines. target='fold:index' lists current checkpoints; then use 'fold:<foldId>:catalog' for a stage directory, 'fold:<foldId>' or 'fold:<foldId>#L<start>-L<end>' for archived lines, 'cut:<compactionId>', 'ingress:<key>', or a bare tool call ID. Optional offset/limit/query/column. ` +
      `action='find': 1–8 literal queries=[...] over completed non-user context groups; returns matches:[{id,tokens,cue}] with x*/r* range IDs that are used ONLY as fold/replace start_id/end_id and are NOT valid read targets. ` +
      `action='fold' or 'replace': rewrite 1–${MAX_FOLD_CHANGES} completed ranges, changes=[{start_id, end_id?, text}], using start_id/end_id from find results or the notice. Use text:null to archive and delete a span. To merge non-adjacent summaries, delete the earlier summary and supply reconciled text for the later span in the same call.`,
    parameters,
    isConcurrencySafe: () => false,
    output: { schema: { type: "string" }, render: (_args, text) => [{ type: "text", text }] },
    async execute(args, exec) {
      const engine = owner(exec.agent);
      if (!engine) throw Error("No active Live Compact session");
      const controller = sessionController(engine, exec.agent, pairing);
      return JSON.stringify(await controller.execute(args, exec));
    },
  });
  let stop, stopGuard;
  try {
    const denial = (exec) => {
      if (!exec.parent && (!exec.rootCallId || exec.rootCallId === exec.callId)) return;
      const engine = owner(exec.agent);
      if (engine?.sessionState.get(exec.agent.session.id)?.penro?.sealed(exec))
        return "Fold must be called alone";
    };
    // All supported hosts run monotonic guards after asynchronous pre-policy.
    // The fallback also protects hosts with only the waterfall extension.
    stopGuard = typeof tools.guard === "function" ? tools.guard(denial)
      : tools.ctx.on("tools/pre-execute", async (exec, next) => {
        const decision = await next();
        const reason = denial(exec);
        return reason && decision?.kind === "allow" ? { kind: "deny", reason } : decision;
      });
    // Run downstream policy first. Never override a veto or safe replacement.
    stop = tools.ctx.on("tools/post-execute", async (exec, result, next) => {
      const decision = await next();
      if (decision?.kind !== "accept" || "value" in decision || "content" in decision) return decision;
      const engine = owner(exec.agent);
      if (!engine) return decision;
      try {
        const replacement = offload(
          engine,
          exec,
          result,
          sessionController(engine, exec.agent, pairing),
          hybridSettings(engine.liveConfig),
        );
        return replacement ? { ...decision, ...replacement } : decision;
      } catch (error) {
        engine.ctx.logger?.warn?.(
          "Live Compact ingress retained original output (" + (error.code || "archive unavailable") + ")",
        );
        return decision;
      }
    });
  } catch (error) {
    stopGuard?.();
    unregister?.();
    throw error;
  }
  return () => {
    stop?.();
    stopGuard?.();
    unregister?.();
  };
}

function sessionController(engine, agent, pairing) {
  const state = engine.stateFor(agent);
  // Tool callbacks belong to the last priced request. Reconfiguring here
  // with empty options would discard its cache-write rate and window.
  return (state.penro ??= new PenroSessionController(engine, state, pairing).configure(agent));
}

// Cordis waterfall next() takes *no* arguments. Changing the request inside a
// listener cannot change the final closure. Intercept the one instance dispatch
// immediately before the waterfall, preserving the host's prepared registration.
function wrap(llm, engines, pairing) {
  const key = typeof llm.streamWithRegistration === "function" ? "streamWithRegistration" : "stream";
  const descriptor = Object.getOwnPropertyDescriptor(llm, key);
  const dispatch = llm[key];
  function wrapped(options, ...rest) {
    let request = options;
    if (options?.sessionId && Array.isArray(options.messages) && pairing.isAgentLoopRequest?.(options)) {
      for (const engine of engines) {
        const state = engine.sessionState.get(options.sessionId);
        const agent = pairing.liveAgent(state);
        if (!agent || !owns(engine, agent)) continue;
        try {
          const controller = sessionController(engine, agent, pairing);
          if (state.frozen || engine.appendOnlyGuard(agent, options) || !hybridSettings(engine.liveConfig).stageFold) {
            controller.invalidateGrant();
            controller.configure(agent, options);
            break;
          }
          const text = controller.notice(agent, options);
          if (text) {
            const notice = pairing.createUserMessage({
              content: [{ type: "text", text }],
              source: { kind: "live-compact-notice" },
            });
            const messages = Object.freeze([...options.messages, notice]);
            request = Object.freeze(pairing.markAgentLoopRequest({ ...options, messages }));
          }
        } catch (error) {
          engine.ctx.logger?.warn?.("Live Compact notice unavailable: " + error.message);
        }
        break;
      }
    }
    return Reflect.apply(dispatch, this, [request, ...rest]);
  }
  Object.defineProperty(llm, key, { configurable: true, writable: true, value: wrapped });
  return () => {
    if (llm[key] !== wrapped) return;
    if (descriptor) Object.defineProperty(llm, key, descriptor);
    else delete llm[key];
  };
}

function join(table, service, engine, install) {
  const key = original(service);
  let hub = table.get(key);
  if (!hub) {
    const engines = new Set();
    hub = { engines, dispose: install(key, engines) };
    table.set(key, hub);
  }
  hub.engines.add(engine);
  return () => {
    if (!hub.engines.delete(engine) || hub.engines.size) return;
    table.delete(key);
    hub.dispose();
  };
}

export function installHybrid(engine, pairing) {
  const tools = engine.hostService("tools");
  if (!tools?.register || !tools.ctx?.on) return;
  // During 1.2.0 HMR the last old preset still owns the shared tool. Earlier
  // replacements and the new root must join once it releases the name. Wait
  // until the registration transaction finishes before inspecting the hub.
  const registry = original(tools);
  const lookup = registry.getRegistration ?? registry.registered ?? registry.get;
  const occupied = () => !registries.has(registry) && lookup?.call(registry, "live_compact_context");
  if (occupied()) {
    let pending, remove;
    const stop = registry.ctx.on("tools/change", () => {
      if (pending) return;
      pending = setImmediate(() => {
        pending = undefined;
        try {
          if (engine.disposed || occupied()) return;
          stop();
          remove = installHybrid(engine, pairing);
        } catch (error) {
          engine.ctx.logger?.warn?.("Live Compact tools unavailable: " + error.message);
        }
      });
    });
    return () => {
      stop();
      clearImmediate(pending);
      remove?.();
    };
  }
  const remove = join(registries, tools, engine, (t, set) => register(t, set, pairing));
  let unwrap;
  try {
    const llm = engine.hostService("llm");
    if (typeof llm?.stream === "function") unwrap = join(streams, llm, engine, (l, set) => wrap(l, set, pairing));
  } catch (error) {
    remove();
    throw error;
  }
  return () => {
    unwrap?.();
    remove();
  };
}

const commandHubs = new WeakMap(), webHubs = new WeakMap();
const hint = "status | preset latest|paper-v1|experimental | freeze | unfreeze";

// A service can be shared by multiple preset revisions. Never use the first
// engine's config, or accept a web session ID as an archive directory.
function controlsFor(engines, pairing) {
  function run(sessionId, request, invokingAgent) {
    if (!sessionId) return null;
    for (const engine of engines) {
      const agent = invokingAgent ?? pairing.liveAgent(engine.sessionState.get(sessionId))
        ?? engine.hostService("agents")?.get?.(sessionId);
      if (agent?.session?.id !== sessionId || !owns(engine, agent)) continue;
      const controller = sessionController(engine, agent, pairing);
      if (request) changeControls(controller.state, agent, request.action, request.preset);
      return controlStatus(engine, agent, controller);
    }
    return null;
  }
  return {
    getStatus: id => run(id),
    action: body => run(body.sessionId, body),
    handler({ agent, rawInput }) {
      const [action, preset, extra] = (String(rawInput ?? "").trim() || "status").split(/\s+/);
      if (extra || (action === "preset"
        ? !["latest", "vnext", "experimental", "paper-v1"].includes(preset)
        : preset || !["status", "freeze", "unfreeze"].includes(action)))
        return { kind: "error", text: "Usage: /live-compact " + hint };
      try {
        const status = run(agent?.session?.id, action === "status" ? null : { action, preset }, agent);
        return status
          ? { kind: "success", text: "Live Compact " + JSON.stringify(status) }
          : { kind: "error", text: "No active Live Compact session" };
      } catch {
        return { kind: "error", text: "Live Compact could not access session controls" };
      }
    },
  };
}

export function installControls(engine, pairing) {
  const cleanup = [];
  function bind(name, table, install) {
    try {
      const service = engine.hostService(name);
      if (typeof service?.register !== "function") return;
      cleanup.push(join(table, service, engine, (host, engines) =>
        install(host, controlsFor(engines, pairing)) ?? (() => {})));
    } catch {
      engine.ctx.logger?.warn?.("Live Compact controls unavailable for " + name);
    }
  }
  bind("commands", commandHubs, (commands, controls) => commands.register({
    name: "live-compact", description: "Live Compact session status, preset and freeze controls",
    input: { hint }, handler: controls.handler,
  }));
  bind("webServer", webHubs, (webServer, controls) => registerLiveCompactDock({ webServer }, controls));
  return () => { for (const dispose of cleanup) dispose(); };
}
