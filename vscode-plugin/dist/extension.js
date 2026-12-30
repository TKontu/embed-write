"use strict";
var __create = Object.create;
var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __getProtoOf = Object.getPrototypeOf;
var __hasOwnProp = Object.prototype.hasOwnProperty;
var __export = (target, all) => {
  for (var name in all)
    __defProp(target, name, { get: all[name], enumerable: true });
};
var __copyProps = (to, from, except, desc) => {
  if (from && typeof from === "object" || typeof from === "function") {
    for (let key of __getOwnPropNames(from))
      if (!__hasOwnProp.call(to, key) && key !== except)
        __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
  }
  return to;
};
var __toESM = (mod, isNodeMode, target) => (target = mod != null ? __create(__getProtoOf(mod)) : {}, __copyProps(
  // If the importer is in node compatibility mode or this is not an ESM
  // file that has been converted to a CommonJS file using a Babel-
  // compatible transform (i.e. "__esModule" has not been set), then set
  // "default" to the CommonJS "module.exports" for node compatibility.
  isNodeMode || !mod || !mod.__esModule ? __defProp(target, "default", { value: mod, enumerable: true }) : target,
  mod
));
var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

// src/extension.ts
var extension_exports = {};
__export(extension_exports, {
  activate: () => activate,
  deactivate: () => deactivate
});
module.exports = __toCommonJS(extension_exports);
var vscode3 = __toESM(require("vscode"));

// ../editor/src/ux-core.js
var DEFAULT_BACKEND_URL = "http://127.0.0.1:8765";
var ALLOWED_LOOPBACK_HOSTS = /* @__PURE__ */ new Set(["127.0.0.1", "localhost", "[::1]", "::1"]);
var LoopbackGuardError = class extends Error {
  /** @param {string} message */
  constructor(message) {
    super(message);
    this.name = "LoopbackGuardError";
  }
};
function assertLoopbackUrl(rawUrl) {
  const trimmed = typeof rawUrl === "string" ? rawUrl.trim() : "";
  if (!trimmed) {
    throw new LoopbackGuardError("Backend URL is required (use http://127.0.0.1:<port>).");
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new LoopbackGuardError(
      "Invalid backend URL. Only local loopback URLs (http://127.0.0.1:<port>, http://localhost:<port>, or http://[::1]:<port>) are permitted."
    );
  }
  if (parsed.protocol !== "http:") {
    throw new LoopbackGuardError(
      `Unsupported protocol "${parsed.protocol}". Only http:// loopback URLs are permitted (I9).`
    );
  }
  if (parsed.username || parsed.password) {
    throw new LoopbackGuardError("Credentials in backend URL are not permitted (I9).");
  }
  const host = parsed.hostname.toLowerCase();
  if (!ALLOWED_LOOPBACK_HOSTS.has(host)) {
    throw new LoopbackGuardError(
      `Refused non-loopback host "${parsed.hostname}". Only 127.0.0.1, localhost, or [::1] is permitted (I9).`
    );
  }
  if (!parsed.port || !/^\d+$/.test(parsed.port)) {
    throw new LoopbackGuardError(
      "Explicit port is required (for example http://127.0.0.1:8765)."
    );
  }
  const portNum = Number(parsed.port);
  if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
    throw new LoopbackGuardError(`Invalid port "${parsed.port}".`);
  }
  const formattedHost = host === "::1" || host === "[::1]" ? "[::1]" : host;
  return `http://${formattedHost}:${portNum}`;
}
var ROLE_SPECS = Object.freeze([
  Object.freeze({
    key: "provide_background_or_context",
    short: "Background",
    label: "Provide background",
    description: "Gives prior context, literature framing, or domain background.",
    color: "#999933",
    cssSlug: "background"
  }),
  Object.freeze({
    key: "propose_or_recommend",
    short: "Propose",
    label: "Propose / recommend",
    description: "Introduces a proposed approach, framework, or design.",
    color: "#332288",
    cssSlug: "propose"
  }),
  Object.freeze({
    key: "describe_method_or_procedure",
    short: "Method",
    label: "Describe method",
    description: "Describes an experimental setup, algorithm, or procedure.",
    color: "#0077BB",
    cssSlug: "method"
  }),
  Object.freeze({
    key: "report_finding_or_observation",
    short: "Finding",
    label: "Report finding",
    description: "Reports an empirical observation or measured outcome.",
    color: "#117733",
    cssSlug: "finding"
  }),
  Object.freeze({
    key: "explain_mechanism_or_cause",
    short: "Mechanism",
    label: "Explain mechanism",
    description: "Explains why a behavior or outcome occurs.",
    color: "#44AA99",
    cssSlug: "mechanism"
  }),
  Object.freeze({
    key: "compare_or_contrast",
    short: "Compare",
    label: "Compare / contrast",
    description: "Contrasts or compares two methods, settings, or outcomes.",
    color: "#EE7733",
    cssSlug: "compare"
  }),
  Object.freeze({
    key: "define_or_classify",
    short: "Define",
    label: "Define / classify",
    description: "Defines a term, category, or formal notion.",
    color: "#AA4499",
    cssSlug: "define"
  }),
  Object.freeze({
    key: "state_limitation_or_caveat",
    short: "Limitation",
    label: "State limitation / caveat",
    description: "States a boundary, constraint, or caveat of a method or result.",
    color: "#882255",
    cssSlug: "limitation"
  }),
  Object.freeze({
    key: "other",
    short: "Other",
    label: "Other",
    description: "Passage outside the eight named rhetorical roles.",
    color: "#777777",
    cssSlug: "other"
  })
]);
var MARK_SPECS = Object.freeze([
  Object.freeze({ key: "hedged", label: "hedged", description: "Uses cautious or qualified phrasing." }),
  Object.freeze({ key: "cites_source", label: "cites source", description: "References external literature or cited work." }),
  Object.freeze({ key: "quantified", label: "quantified", description: "Includes explicit numbers, counts, or magnitudes." }),
  Object.freeze({ key: "evaluative", label: "evaluative", description: "Expresses a descriptive assessment of behavior or trade-offs." }),
  Object.freeze({ key: "comparative_or_contrastive", label: "comparative", description: "Marks a comparison or contrast between alternatives." }),
  Object.freeze({ key: "causal_or_explanatory", label: "causal", description: "Expresses a cause, effect, or explanatory link." }),
  Object.freeze({ key: "signposting_or_metadiscourse", label: "signposting", description: "Guides the reader through structure or argument flow." }),
  Object.freeze({ key: "states_own_conclusion", label: "own conclusion", description: "States a claim or takeaway attributed to this text." })
]);
var LEGEND_CONFIDENCE_KEY = Object.freeze([
  Object.freeze({
    variant: "solid",
    sampleLabel: "Method",
    sampleColor: "#0077BB",
    text: "Solid pill: high confidence at or above tau"
  }),
  Object.freeze({
    variant: "soft",
    sampleLabel: "Method",
    sampleColor: "#0077BB",
    text: "Outlined pill: moderate confidence"
  })
]);
var LEGEND_SPEC = Object.freeze({
  title: "Legend",
  rolesTitle: "Rhetorical Roles",
  marksTitle: "Discourse Marks",
  confidenceKey: LEGEND_CONFIDENCE_KEY,
  roles: ROLE_SPECS,
  marks: MARK_SPECS
});
function getLegendSpec() {
  return LEGEND_SPEC;
}
var ROLE_ALIAS_MAP = (() => {
  const map = {};
  for (const spec of ROLE_SPECS) {
    map[spec.key] = spec;
    map[spec.cssSlug] = spec;
    map[spec.short.toLowerCase()] = spec;
  }
  const bySlug = (slug) => ROLE_SPECS.find((r) => r.cssSlug === slug) ?? ROLE_SPECS[ROLE_SPECS.length - 1];
  map.context = bySlug("background");
  map.gap = bySlug("limitation");
  map.implication = bySlug("propose");
  return map;
})();
var MARK_ALIAS_MAP = (() => {
  const map = {};
  for (const spec of MARK_SPECS) {
    map[spec.key] = spec;
    map[spec.label.toLowerCase()] = spec;
  }
  return map;
})();
function getRoleSpec(rawRole) {
  if (typeof rawRole !== "string") return null;
  const key = rawRole.trim().toLowerCase();
  if (!key) return null;
  return ROLE_ALIAS_MAP[key] ?? null;
}
var FORBIDDEN_I8_RE = /quality|score|coherence|correct/i;
var FORBIDDEN_D197_RE = /(?<![A-Za-z])(?:qualities|coherent|fillers?|fluffy?|cuttable|trims?|trimmed|trimming|keeps?|keeping|cuts?|cutting|deletes?|deleted|deleting|removes?|removed|removing|rewrites?|rewritten|rewriting|throat[_ -]clearing|empty[_ -]metadiscourse|bloat(?:ed)?|verbose|verbosity|wordy|shortens?|shortened|shortening|condenses?|condensed|condensing|eliminates?|eliminated|eliminating|must[_ -]fix|should[_ -](?:cut|trim|delete|remove|rewrite|shorten))(?![A-Za-z])/i;
var RAW_FLOAT_RE = /\b0\.\d{3,}/;
function sanitizeObjectiveText(raw) {
  if (typeof raw !== "string") return "";
  const trimmed = raw.trim();
  if (!trimmed || FORBIDDEN_I8_RE.test(trimmed) || FORBIDDEN_D197_RE.test(trimmed)) return "";
  return trimmed;
}
function hasRawFloat(text) {
  return typeof text === "string" && RAW_FLOAT_RE.test(text);
}
function formatConfidenceTier(value) {
  const n = typeof value === "number" && Number.isFinite(value) ? value : 0;
  if (n >= 0.8) return "High";
  if (n >= 0.55) return "Moderate";
  return "Low";
}
function formatPercent(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "";
  return `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%`;
}
var GUIDING_NOTE_PRIORITY = Object.freeze([
  "cross_section_consistency",
  "source_coverage",
  "section_pacing",
  "redundancy",
  "contextual_density"
]);
function makePairKey(first, second) {
  if (typeof first !== "string" || typeof second !== "string") return "";
  const a = first.trim();
  const b = second.trim();
  if (!a || !b || a === b) return "";
  return a <= b ? `${a}\0${b}` : `${b}\0${a}`;
}
function flattenBatchSignals(response) {
  if (!response || !Array.isArray(response.results)) return [];
  const out = [];
  for (const entry of response.results) {
    if (!entry || typeof entry !== "object") continue;
    const inner = entry.result && typeof entry.result === "object" ? entry.result : entry;
    const fallbackId = typeof inner.node_id === "string" ? inner.node_id : typeof entry.id === "string" ? entry.id : "";
    const sigs = Array.isArray(inner.signals) ? inner.signals : [];
    for (const sig of sigs) {
      if (!sig || typeof sig !== "object") continue;
      out.push({
        ...sig,
        node_id: typeof sig.node_id === "string" && sig.node_id ? sig.node_id : fallbackId
      });
    }
  }
  return out;
}
function stripSentenceSuffix(nodeId) {
  if (typeof nodeId !== "string") return "";
  return nodeId.trim().replace(/::s\d+$/, "");
}
function extractParagraphRole(nodeId, signals) {
  const baseNodeId = stripSentenceSuffix(nodeId);
  if (!baseNodeId || !Array.isArray(signals)) return null;
  let sentenceFallback = null;
  for (const sig of signals) {
    if (!sig || sig.kind !== "move") continue;
    const rawId = typeof sig.node_id === "string" ? sig.node_id.trim() : "";
    const isExact = rawId === nodeId;
    const isChild = !isExact && stripSentenceSuffix(rawId) === baseNodeId;
    if (!isExact && !isChild) continue;
    const val = sig.value && typeof sig.value === "object" && !Array.isArray(sig.value) ? (
      /** @type {Record<string, unknown>} */
      sig.value
    ) : null;
    const rawRole = val ? val.role ?? val.move ?? val.label : sig.value;
    const resolved = getRoleSpec(rawRole);
    if (!resolved) continue;
    if (isExact) return resolved;
    if (!sentenceFallback) sentenceFallback = resolved;
  }
  return sentenceFallback;
}
function formatConciseTag(raw, maxLen = 20) {
  const clean = sanitizeObjectiveText(raw);
  if (!clean || hasRawFloat(clean)) return "";
  const collapsed = clean.replace(/\s+/g, " ").trim();
  if (collapsed.length <= maxLen) return collapsed;
  return `${collapsed.slice(0, Math.max(1, maxLen - 1)).trimEnd()}\u2026`;
}
function buildGuidingNoteCandidate(sig, nodeId, textById, sourcesAttached, suppressedPairKeys, sectionTitleById) {
  const kind = (
    /** @type {ParagraphGuidingNote['kind']} */
    sig.kind
  );
  const priority = GUIDING_NOTE_PRIORITY.indexOf(kind);
  if (priority < 0) return null;
  if (kind === "source_coverage" && !sourcesAttached) return null;
  const val = sig.value && typeof sig.value === "object" && !Array.isArray(sig.value) ? (
    /** @type {Record<string, any>} */
    sig.value
  ) : {};
  const ev = val.evidence && typeof val.evidence === "object" && !Array.isArray(val.evidence) ? (
    /** @type {Record<string, any>} */
    val.evidence
  ) : {};
  const pairObj = val.pair && typeof val.pair === "object" && !Array.isArray(val.pair) ? (
    /** @type {Record<string, any>} */
    val.pair
  ) : null;
  const anchorA = pairObj?.anchor_a && typeof pairObj.anchor_a === "object" && !Array.isArray(pairObj.anchor_a) ? (
    /** @type {Record<string, any>} */
    pairObj.anchor_a
  ) : null;
  const anchorB = pairObj?.anchor_b && typeof pairObj.anchor_b === "object" && !Array.isArray(pairObj.anchor_b) ? (
    /** @type {Record<string, any>} */
    pairObj.anchor_b
  ) : null;
  const baseNodeId = stripSentenceSuffix(nodeId);
  if (!baseNodeId) return null;
  const sigBaseId = stripSentenceSuffix(sig.node_id);
  const anchorAId = stripSentenceSuffix(anchorA?.node_id);
  const anchorBId = stripSentenceSuffix(anchorB?.node_id);
  const selfAnchor = anchorAId === baseNodeId ? anchorA : anchorBId === baseNodeId ? anchorB : anchorA;
  const peerAnchor = anchorBId && anchorBId !== baseNodeId ? anchorB : anchorAId && anchorAId !== baseNodeId ? anchorA : anchorB;
  const anchorPeerId = stripSentenceSuffix(peerAnchor?.node_id);
  const anchorSelfText = typeof selfAnchor?.sentence_text === "string" && selfAnchor.sentence_text.trim() ? selfAnchor.sentence_text.trim() : typeof selfAnchor?.context_text === "string" && selfAnchor.context_text.trim() ? selfAnchor.context_text.trim() : "";
  const anchorPeerText = typeof peerAnchor?.sentence_text === "string" && peerAnchor.sentence_text.trim() ? peerAnchor.sentence_text.trim() : typeof peerAnchor?.context_text === "string" && peerAnchor.context_text.trim() ? peerAnchor.context_text.trim() : "";
  const rawPeerId = typeof val.peer_node_id === "string" && val.peer_node_id.trim() ? val.peer_node_id.trim() : typeof val.other_node_id === "string" && val.other_node_id.trim() ? val.other_node_id.trim() : typeof ev.peer_node_id === "string" && ev.peer_node_id.trim() ? ev.peer_node_id.trim() : anchorPeerId;
  const peerId = stripSentenceSuffix(rawPeerId);
  const rawBestMatchId = typeof val.best_match_unit_id === "string" && val.best_match_unit_id.trim() ? val.best_match_unit_id.trim() : typeof ev.best_match_unit_id === "string" && ev.best_match_unit_id.trim() ? ev.best_match_unit_id.trim() : "";
  const bestMatchId = stripSentenceSuffix(rawBestMatchId);
  const appliesToNode = sigBaseId === baseNodeId || kind === "source_coverage" && bestMatchId === baseNodeId || (kind === "cross_section_consistency" || kind === "redundancy") && (anchorAId === baseNodeId || anchorBId === baseNodeId);
  if (!appliesToNode) return null;
  const factId = String(val.fact_id ?? ev.fact_id ?? sig.node_id ?? "").trim();
  const first = kind === "source_coverage" ? `source_coverage:${factId || baseNodeId}` : baseNodeId;
  const second = peerId || bestMatchId || `${kind}:${sig.subkind ?? "note"}`;
  const pairKey = makePairKey(first, second);
  if (pairKey && suppressedPairKeys.has(pairKey)) return null;
  const tier = formatConfidenceTier(sig.confidence);
  const currentText = String(anchorSelfText || val.text_a || ev.text_a || textById.get(baseNodeId) || textById.get(nodeId) || "").trim();
  if (kind === "cross_section_consistency") {
    const peerText = String(anchorPeerText || val.text_b || ev.text_b || (peerId ? textById.get(peerId) ?? "" : "")).trim();
    const rawPeerSection = peerAnchor?.section_heading ?? val.peer_section_heading ?? val.section_b_heading ?? ev.peer_section_heading ?? (peerId ? sectionTitleById?.get(peerId) : "");
    const peerSection = formatConciseTag(rawPeerSection, 18);
    const pillLabel = peerSection ? `Conflict vs ${peerSection}` : "Cross-section conflict";
    return {
      priority,
      kind,
      nodeId,
      pillLabel,
      title: peerSection ? `Consistency vs ${peerSection}` : "Cross-section consistency",
      tier,
      summary: peerSection ? `Related statement appears in ${peerSection} with differing details.` : "Related statement appears in another section with differing details.",
      currentText,
      peerLabel: peerSection ? `${peerSection} passage` : "Other section passage",
      peerText: peerText || "Related passage in another section.",
      suppressionPair: { first, second }
    };
  }
  if (kind === "source_coverage") {
    const factText = String(val.fact_text ?? ev.fact_text ?? "").trim();
    const simPct = formatPercent(val.best_similarity ?? ev.best_similarity);
    const topicTag = formatConciseTag(val.topic ?? val.source_title ?? ev.topic ?? ev.source_title, 18);
    const pillLabel = topicTag ? `Source: ${topicTag}` : "Unaddressed source";
    return {
      priority,
      kind,
      nodeId,
      pillLabel,
      title: "Source coverage",
      tier,
      summary: simPct ? `Attached source item relates to this passage (${simPct} overlap).` : "Attached source item relates to this passage.",
      currentText,
      peerLabel: "Source item",
      peerText: factText || "Attached source material.",
      suppressionPair: { first, second }
    };
  }
  if (kind === "section_pacing") {
    const observed = typeof val.observed === "number" && Number.isFinite(val.observed) ? Math.round(val.observed) : null;
    const low = typeof val.low_bound === "number" && Number.isFinite(val.low_bound) ? Math.round(val.low_bound) : null;
    const high = typeof val.high_bound === "number" && Number.isFinite(val.high_bound) ? Math.round(val.high_bound) : null;
    const rawMissingMove = val.missing_move ?? val.missing_role ?? ev.missing_move ?? ev.missing_role;
    const missingSpec = getRoleSpec(rawMissingMove);
    const missingTag = missingSpec ? missingSpec.short : formatConciseTag(rawMissingMove, 16);
    const dir = typeof val.direction === "string" ? val.direction.trim().toLowerCase() : "";
    let pillLabel = "Section pacing";
    if (missingTag) {
      pillLabel = `Missing: ${missingTag}`;
    } else if (dir === "below_envelope" || observed !== null && low !== null && observed < low) {
      pillLabel = "Short section";
    } else if (dir === "above_envelope" || observed !== null && high !== null && observed > high) {
      pillLabel = "Long section";
    }
    const summary = missingTag ? `Expected section move (${missingTag}) does not appear in this section.` : observed !== null && low !== null && high !== null ? `Section length is ${observed} words compared to the typical ${low}\u2013${high} range.` : "Section length differs from the typical range for this section type.";
    return {
      priority,
      kind,
      nodeId,
      pillLabel,
      title: "Section pacing",
      tier,
      summary,
      currentText,
      peerLabel: "Reference envelope",
      peerText: low !== null && high !== null ? `Typical range: ${low}\u2013${high} words.` : "Based on reference section pacing.",
      suppressionPair: { first, second }
    };
  }
  if (kind === "redundancy") {
    const simPct = formatPercent(val.similarity ?? ev.similarity);
    const peerText = String(anchorPeerText || val.text_b || ev.text_b || (peerId ? textById.get(peerId) ?? "" : "")).trim();
    return {
      priority,
      kind,
      nodeId,
      pillLabel: "Repeated passage",
      title: "Repeated passage",
      tier,
      summary: simPct ? `Similar wording appears in another passage (${simPct} similarity).` : "Similar wording appears in another passage.",
      currentText,
      peerLabel: "Matching passage",
      peerText: peerText || "Related passage elsewhere in this document.",
      suppressionPair: { first, second }
    };
  }
  return {
    priority,
    kind: "contextual_density",
    nodeId,
    pillLabel: "Sparse detail",
    title: "Contextual density",
    tier,
    summary: "Passage has lower concrete-detail density than surrounding paragraphs.",
    currentText,
    peerLabel: "Context",
    peerText: "Descriptive observation for this paragraph.",
    suppressionPair: { first, second }
  };
}
function selectParagraphGuidingNote(nodeId, signals, opts = {}) {
  if (!nodeId || !Array.isArray(signals) || signals.length === 0) return null;
  const sourcesAttached = opts.sourcesAttached === true;
  const suppressed = opts.suppressedPairKeys ?? /* @__PURE__ */ new Set();
  const textById = opts.textById ?? /* @__PURE__ */ new Map();
  const sectionTitleById = opts.sectionTitleById;
  const candidates = [];
  const seenKeys = /* @__PURE__ */ new Set();
  for (const sig of signals) {
    if (!sig || typeof sig !== "object") continue;
    const note = buildGuidingNoteCandidate(sig, nodeId, textById, sourcesAttached, suppressed, sectionTitleById);
    if (!note) continue;
    const key = `${note.kind}:${makePairKey(note.suppressionPair.first, note.suppressionPair.second)}`;
    if (seenKeys.has(key)) continue;
    seenKeys.add(key);
    candidates.push(note);
  }
  if (candidates.length === 0) return null;
  candidates.sort((a, b) => a.priority - b.priority);
  const top = candidates[0];
  const additionalCount = candidates.length - 1;
  if (additionalCount > 0) {
    return {
      ...top,
      pillLabel: `${top.pillLabel} (+${additionalCount})`,
      additionalCount
    };
  }
  return top;
}
function extractAllIssues(signals, opts = {}) {
  if (!Array.isArray(signals) || signals.length === 0) return [];
  const sourcesAttached = opts.sourcesAttached === true;
  const suppressed = opts.suppressedPairKeys ?? /* @__PURE__ */ new Set();
  const textById = opts.textById ?? /* @__PURE__ */ new Map();
  const sectionTitleById = opts.sectionTitleById;
  const seenKeys = /* @__PURE__ */ new Set();
  const items = [];
  for (const sig of signals) {
    if (!sig || typeof sig !== "object") continue;
    const targetId = stripSentenceSuffix(sig.node_id);
    const note = buildGuidingNoteCandidate(sig, targetId, textById, sourcesAttached, suppressed, sectionTitleById);
    if (!note) continue;
    const key = `${note.kind}:${makePairKey(note.suppressionPair.first, note.suppressionPair.second)}`;
    if (seenKeys.has(key)) continue;
    seenKeys.add(key);
    items.push(note);
  }
  items.sort((a, b) => a.priority - b.priority);
  return items;
}
function extractSourceItems(signals, sourcesAttached) {
  if (!sourcesAttached || !Array.isArray(signals)) return [];
  const out = [];
  const seen = /* @__PURE__ */ new Set();
  for (const sig of signals) {
    if (!sig || sig.kind !== "source_coverage") continue;
    const val = sig.value && typeof sig.value === "object" && !Array.isArray(sig.value) ? (
      /** @type {Record<string, any>} */
      sig.value
    ) : {};
    const ev = val.evidence && typeof val.evidence === "object" && !Array.isArray(val.evidence) ? (
      /** @type {Record<string, any>} */
      val.evidence
    ) : {};
    const factId = String(val.fact_id ?? ev.fact_id ?? sig.node_id ?? `src-${out.length + 1}`).trim();
    if (seen.has(factId)) continue;
    seen.add(factId);
    const factText = String(val.fact_text ?? ev.fact_text ?? "Attached source item.").trim();
    const simPct = formatPercent(val.best_similarity ?? ev.best_similarity);
    const tier = formatConfidenceTier(sig.confidence);
    out.push({
      id: factId,
      factId,
      factText,
      nodeId: String(val.best_match_unit_id ?? ev.best_match_unit_id ?? sig.node_id ?? ""),
      tier,
      overlapLabel: simPct ? `${simPct} overlap` : tier,
      summary: simPct ? `Source statement shows ${simPct} topical overlap with the draft.` : "Source statement relates to the current draft."
    });
  }
  return out;
}

// src/client.ts
var DEFAULT_PROPOSALS_PATH = "/v1/proposals";
function normalizeLoopbackPath(rawPath, fallback) {
  if (rawPath === void 0) return fallback;
  const trimmed = rawPath.trim();
  if (!trimmed) return fallback;
  if (!trimmed.startsWith("/") || trimmed.startsWith("//") || /[\s@\\]/.test(trimmed)) {
    throw new LoopbackGuardError(`Invalid loopback endpoint path: "${rawPath}"`);
  }
  return trimmed;
}
function createFetchTransport(fetchImpl = globalThis.fetch) {
  return async (req) => {
    const res = await fetchImpl(req.url, {
      method: req.method,
      headers: req.headers,
      body: req.body,
      signal: req.signal
    });
    const text = await res.text();
    let json = null;
    if (text.trim()) {
      try {
        json = JSON.parse(text);
      } catch {
        json = null;
      }
    }
    return { status: res.status, json };
  };
}
var LoopbackAnalysisClient = class {
  constructor(backendUrl = DEFAULT_BACKEND_URL, transport = createFetchTransport(), options) {
    this.latestReqSeq = 0;
    this.backendUrl = assertLoopbackUrl(backendUrl);
    this.transport = transport;
    this.proposalsPath = normalizeLoopbackPath(options?.proposalsPath, DEFAULT_PROPOSALS_PATH);
  }
  getBackendUrl() {
    return this.backendUrl;
  }
  setBackendUrl(nextUrl) {
    const normalized = assertLoopbackUrl(nextUrl);
    this.backendUrl = normalized;
    return normalized;
  }
  async checkHealth(signal) {
    const base = assertLoopbackUrl(this.backendUrl);
    const res = await this.transport({
      url: `${base}/v1/health`,
      method: "GET",
      signal
    });
    if (res.status < 200 || res.status >= 300) {
      return { ok: false, sourcesAttached: false };
    }
    const body = res.json && typeof res.json === "object" ? res.json : {};
    return {
      ok: body.ok !== false,
      sourcesAttached: body.sources_attached === true
    };
  }
  async postBatch(items, opts) {
    const base = assertLoopbackUrl(this.backendUrl);
    if (opts.reqSeq < this.latestReqSeq) {
      return null;
    }
    this.latestReqSeq = opts.reqSeq;
    const res = await this.transport({
      url: `${base}/v1/batch`,
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ req_seq: opts.reqSeq, items }),
      signal: opts.signal
    });
    if (opts.signal?.aborted || opts.reqSeq < this.latestReqSeq) {
      return null;
    }
    if (res.status < 200 || res.status >= 300) {
      throw new Error(`Local analysis server returned HTTP ${res.status}`);
    }
    const payload = res.json;
    let normalized;
    if (Array.isArray(payload)) {
      normalized = { results: payload };
    } else if (payload && typeof payload === "object") {
      const rec = payload;
      normalized = {
        results: Array.isArray(rec.results) ? rec.results : [],
        sources_attached: rec.sources_attached === true ? true : void 0
      };
    } else {
      normalized = { results: [] };
    }
    return {
      response: normalized,
      signals: flattenBatchSignals(normalized),
      sourcesAttached: normalized.sources_attached === true
    };
  }
  async requestProposals(payload, signal, proposalsPath) {
    const base = assertLoopbackUrl(this.backendUrl);
    const path = normalizeLoopbackPath(proposalsPath, this.proposalsPath);
    const targetUrl = `${base}${path}`;
    if (new URL(targetUrl).origin !== new URL(base).origin) {
      throw new LoopbackGuardError(`Proposal endpoint escaped loopback origin: "${path}"`);
    }
    const res = await this.transport({
      url: targetUrl,
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
      signal
    });
    if (res.status < 200 || res.status >= 300) {
      throw new Error(`Local proposal endpoint returned HTTP ${res.status}`);
    }
    const body = res.json && typeof res.json === "object" ? res.json : {};
    const rawCandidates = Array.isArray(body.candidates) ? body.candidates : [];
    const candidates = [];
    for (let idx = 0; idx < rawCandidates.length; idx += 1) {
      const c = rawCandidates[idx];
      if (!c || typeof c !== "object") continue;
      const rec = c;
      const text = typeof rec.text === "string" ? rec.text : "";
      if (!text.trim()) continue;
      candidates.push({
        id: typeof rec.id === "string" && rec.id ? rec.id : `cand-${idx + 1}`,
        text,
        rationale: typeof rec.rationale === "string" ? rec.rationale : void 0,
        checks: rec.checks && typeof rec.checks === "object" && !Array.isArray(rec.checks) ? rec.checks : void 0
      });
    }
    return { candidates };
  }
};

// src/decorations.ts
var vscode = __toESM(require("vscode"));

// ../editor/src/writing-mode.js
var SENTENCE_STATES = Object.freeze({
  COMPOSING: "COMPOSING",
  EDITING_MUTED: "EDITING_MUTED",
  SCORED: "SCORED"
});
var WRITING_MODE_TRIGGERS = Object.freeze({
  PUNCTUATION_SPACE: "punctuation_space",
  CURSOR_EXIT: "cursor_exit",
  PASTE_UNDO: "paste_undo",
  SAVE_BLUR: "save_blur",
  INITIAL: "initial"
});
var DEFAULT_TIMINGS = Object.freeze({
  punctuationSpaceMs: 350,
  cursorExitDwellMs: 400,
  cursorExitMinWords: 3,
  pasteUndoMs: 250,
  saveBlurMs: 0
});
var ABBREV_SINGLE_RE = /(?:^|[\s(\["'—–-])(?:fig|eq|sec|ref|tab|vs|cf|etc|dr|prof|no|vol)\.$/i;
var ABBREV_DOTTED_RE = /(?:^|[\s(\["'—–-])(?:e\.g|i\.e)\.$/i;
var ABBREV_ET_AL_RE = /(?:^|[\s(\["'—–-])et\s+al\.$/i;
var SINGLE_CAPITAL_INITIAL_RE = /(?:^|[\s(\["'—–-])[A-Z]\.$/;
var BOUNDARY_RE = /([.?!])(["')\]]*)(\s+|$)/g;
function isIgnoredPeriod(text, punctIndex, punctChar) {
  if (punctChar !== ".") return false;
  if (punctIndex > 0 && /\d/.test(text[punctIndex - 1]) && punctIndex + 1 < text.length && /\d/.test(text[punctIndex + 1])) {
    return true;
  }
  const prefix = text.slice(0, punctIndex + 1);
  if (ABBREV_ET_AL_RE.test(prefix)) return true;
  if (ABBREV_DOTTED_RE.test(prefix)) return true;
  if (ABBREV_SINGLE_RE.test(prefix)) return true;
  if (SINGLE_CAPITAL_INITIAL_RE.test(prefix)) return true;
  return false;
}
function trimSpan(text, rawStart, rawEnd) {
  let start = rawStart;
  let end = rawEnd;
  while (start < end && /\s/.test(text[start])) start += 1;
  while (end > start && /\s/.test(text[end - 1])) end -= 1;
  if (start >= end) return null;
  return { text: text.slice(start, end), start, end };
}
function splitCompletedSentences(text, opts = {}) {
  if (typeof text !== "string" || text.trim().length === 0) {
    return { completed: [], incomplete: null };
  }
  const requireTrailingSpace = opts.requireTrailingSpace === true;
  const completed = [];
  let cursor = 0;
  BOUNDARY_RE.lastIndex = 0;
  let match;
  while ((match = BOUNDARY_RE.exec(text)) !== null) {
    const punctChar = match[1];
    const closers = match[2] ?? "";
    const trailingWs = match[3] ?? "";
    const punctIndex = match.index;
    const isEof = trailingWs.length === 0;
    if (isEof && requireTrailingSpace) continue;
    if (isIgnoredPeriod(text, punctIndex, punctChar)) continue;
    const sentEnd = punctIndex + 1 + closers.length;
    const span = trimSpan(text, cursor, sentEnd);
    if (span) completed.push(span);
    cursor = sentEnd + trailingWs.length;
  }
  const incomplete = cursor < text.length ? trimSpan(text, cursor, text.length) : null;
  return { completed, incomplete };
}
function countWords(text) {
  if (typeof text !== "string") return 0;
  const trimmed = text.trim();
  if (!trimmed) return 0;
  return trimmed.split(/\s+/).filter(Boolean).length;
}
function endsWithCompletedSentenceBoundary(text, offset) {
  if (typeof text !== "string" || typeof offset !== "number" || offset <= 0) return false;
  const clamped = Math.min(text.length, Math.max(0, offset));
  const before = text.slice(0, clamped);
  const m = /([.?!])(["')\]]*)(\s+)$/.exec(before);
  if (!m) return false;
  const punctIndex = m.index;
  const punctChar = m[1];
  return !isIgnoredPeriod(before, punctIndex, punctChar);
}
function endsWithTerminalPunctuation(text) {
  if (typeof text !== "string") return false;
  const trimmed = text.trimEnd();
  if (!trimmed) return false;
  const m = /([.?!])(["')\]]*)$/.exec(trimmed);
  if (!m) return false;
  return !isIgnoredPeriod(trimmed, m.index, m[1]);
}
function createWritingModeController(opts = {}) {
  const endpoint = opts.endpoint ?? "http://127.0.0.1:8765/v1/batch";
  const fetchImpl = opts.fetchImpl ?? globalThis.fetch;
  const customDispatch = opts.dispatchBatch;
  const timings = { ...DEFAULT_TIMINGS, ...opts.timings ?? {} };
  const onBatchResult = opts.onBatchResult;
  const onError = opts.onError;
  const onStateChange = opts.onStateChange;
  let disposed = false;
  let reqSeq = 0;
  let activeAbort = null;
  let dispatchTimer = null;
  let cursorExitTimer = null;
  let pendingExitKey = null;
  let activeParagraphId = null;
  let activeCaret = null;
  let lastDirtySentence = null;
  let latestBlocks = [];
  const scoredTextsByNode = /* @__PURE__ */ new Map();
  const cachedOverlayByNode = /* @__PURE__ */ new Map();
  const sentenceStatesByNode = /* @__PURE__ */ new Map();
  function clearDispatchTimer() {
    if (dispatchTimer !== null) {
      clearTimeout(dispatchTimer);
      dispatchTimer = null;
    }
  }
  function clearCursorExitTimer() {
    if (cursorExitTimer !== null) {
      clearTimeout(cursorExitTimer);
      cursorExitTimer = null;
    }
    pendingExitKey = null;
  }
  function abortInFlight() {
    if (activeAbort) {
      try {
        activeAbort.abort();
      } catch {
      }
      activeAbort = null;
    }
  }
  function syncBlockStates(blocks, caret, markCaretDirty) {
    latestBlocks = blocks.map((b) => ({
      nodeId: String(b.nodeId ?? ""),
      text: typeof b.text === "string" ? b.text : "",
      sectionId: typeof b.sectionId === "string" ? b.sectionId : "doc",
      sectionHeading: typeof b.sectionHeading === "string" ? b.sectionHeading : ""
    }));
    activeCaret = caret ? { nodeId: caret.nodeId, offset: caret.offset } : null;
    activeParagraphId = caret?.nodeId ?? null;
    const liveNodeIds = /* @__PURE__ */ new Set();
    for (const block of latestBlocks) {
      liveNodeIds.add(block.nodeId);
      const isCaretBlock = caret !== null && caret.nodeId === block.nodeId;
      const split = splitCompletedSentences(block.text, { requireTrailingSpace: isCaretBlock });
      const scoredSet = scoredTextsByNode.get(block.nodeId) ?? /* @__PURE__ */ new Set();
      const prevStates = sentenceStatesByNode.get(block.nodeId) ?? [];
      const cachedOverlay = cachedOverlayByNode.get(block.nodeId) ?? null;
      const entries = [];
      let idx = 0;
      for (const s of split.completed) {
        const caretInside = isCaretBlock && caret.offset >= s.start && caret.offset <= s.end;
        const wasScored = scoredSet.has(s.text);
        const prevAtIdx = prevStates[idx];
        let state = SENTENCE_STATES.SCORED;
        if (caretInside && markCaretDirty && !wasScored) {
          state = prevAtIdx?.state === SENTENCE_STATES.SCORED || scoredSet.size > 0 ? SENTENCE_STATES.EDITING_MUTED : SENTENCE_STATES.COMPOSING;
        } else if (!wasScored && prevAtIdx && prevAtIdx.state !== SENTENCE_STATES.SCORED) {
          state = prevAtIdx.state;
        } else if (!wasScored && scoredSet.size === 0 && isCaretBlock && caretInside) {
          state = SENTENCE_STATES.COMPOSING;
        }
        entries.push({
          index: idx,
          start: s.start,
          end: s.end,
          text: s.text,
          state,
          completed: true,
          cachedOverlay: state === SENTENCE_STATES.SCORED ? cachedOverlay : null
        });
        idx += 1;
      }
      if (split.incomplete) {
        const s = split.incomplete;
        const prevAtIdx = prevStates[idx];
        const hadScoredHere = prevAtIdx?.state === SENTENCE_STATES.SCORED || idx === 0 && scoredSet.size > 0 && split.completed.length === 0;
        const state = hadScoredHere ? SENTENCE_STATES.EDITING_MUTED : SENTENCE_STATES.COMPOSING;
        entries.push({
          index: idx,
          start: s.start,
          end: s.end,
          text: s.text,
          state,
          completed: false,
          cachedOverlay: null
        });
      }
      sentenceStatesByNode.set(block.nodeId, entries);
      if (isCaretBlock && markCaretDirty) {
        const activeEntry = findSentenceAtOffset(entries, caret.offset);
        if (activeEntry && activeEntry.state !== SENTENCE_STATES.SCORED) {
          lastDirtySentence = {
            nodeId: block.nodeId,
            sentenceIndex: activeEntry.index,
            text: activeEntry.text
          };
        }
      }
    }
    for (const oldId of [...sentenceStatesByNode.keys()]) {
      if (!liveNodeIds.has(oldId)) {
        sentenceStatesByNode.delete(oldId);
      }
    }
    onStateChange?.({ activeParagraphId });
  }
  function findSentenceAtOffset(entries, offset) {
    for (const e of entries) {
      if (offset >= e.start && offset <= e.end) return e;
    }
    return entries.length > 0 ? entries[entries.length - 1] : null;
  }
  function recordScoredResponse(response, sealedBlocks) {
    for (const b of sealedBlocks) {
      const split = splitCompletedSentences(b.text);
      const set = new Set(split.completed.map((s) => s.text));
      if (split.incomplete && split.incomplete.text) {
        set.add(split.incomplete.text);
      }
      scoredTextsByNode.set(b.nodeId, set);
    }
    if (response && typeof response === "object") {
      const results = Array.isArray(response) ? response : Array.isArray(
        /** @type {any} */
        response.results
      ) ? (
        /** @type {any} */
        response.results
      ) : [];
      for (const entry of results) {
        if (!entry || typeof entry !== "object") continue;
        const inner = entry.result && typeof entry.result === "object" ? entry.result : entry;
        const nodeId = typeof inner.node_id === "string" ? inner.node_id : typeof entry.id === "string" ? entry.id : "";
        if (nodeId && Array.isArray(inner.signals)) {
          cachedOverlayByNode.set(nodeId, inner.signals);
        }
      }
    }
    for (const b of latestBlocks) {
      const entries = sentenceStatesByNode.get(b.nodeId);
      if (!entries) continue;
      const scoredSet = scoredTextsByNode.get(b.nodeId) ?? /* @__PURE__ */ new Set();
      const overlay = cachedOverlayByNode.get(b.nodeId) ?? null;
      for (const e of entries) {
        if (scoredSet.has(e.text)) {
          e.state = SENTENCE_STATES.SCORED;
          e.cachedOverlay = overlay;
        }
      }
    }
  }
  async function dispatchSealed(blocks, trigger) {
    if (disposed) return null;
    clearDispatchTimer();
    clearCursorExitTimer();
    abortInFlight();
    const mySeq = ++reqSeq;
    const controller = new AbortController();
    activeAbort = controller;
    const nonEmpty = blocks.filter((b) => typeof b.text === "string" && b.text.trim().length > 0);
    const items = nonEmpty.map((b) => ({
      node_id: b.nodeId,
      text: b.text,
      level: (
        /** @type {const} */
        "paragraph"
      ),
      section_id: b.sectionId ?? "doc",
      section_heading: b.sectionHeading ?? ""
    }));
    try {
      let response;
      if (customDispatch) {
        response = await customDispatch({ items, reqSeq: mySeq, trigger, signal: controller.signal });
      } else {
        const res = await fetchImpl(endpoint, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ req_seq: mySeq, items }),
          signal: controller.signal
        });
        if (!res.ok) throw new Error(`writing-mode batch failed (HTTP ${res.status})`);
        response = await res.json();
      }
      if (disposed || mySeq !== reqSeq || controller.signal.aborted) return null;
      activeAbort = null;
      lastDirtySentence = null;
      recordScoredResponse(response, nonEmpty);
      onBatchResult?.(response, { reqSeq: mySeq, trigger, items: items.length });
      return response;
    } catch (err) {
      if (disposed || mySeq !== reqSeq || controller.signal.aborted || err && /** @type {any} */
      err.name === "AbortError") {
        return null;
      }
      onError?.(err instanceof Error ? err : new Error(String(err)));
      return null;
    }
  }
  function scheduleSealed(blocks, trigger, delayMs) {
    if (disposed) return;
    clearDispatchTimer();
    const snapshot = blocks.map((b) => ({ ...b }));
    if (delayMs <= 0) {
      void dispatchSealed(snapshot, trigger);
      return;
    }
    dispatchTimer = setTimeout(() => {
      dispatchTimer = null;
      void dispatchSealed(snapshot, trigger);
    }, delayMs);
    dispatchTimer?.unref?.();
  }
  return {
    /**
     * Initial document load: seals all existing completed blocks and dispatches once.
     * @param {{ blocks: BlockInput[] }} params
     */
    async analyzeInitial({ blocks }) {
      if (disposed) return null;
      syncBlockStates(blocks, null, false);
      return dispatchSealed(latestBlocks, WRITING_MODE_TRIGGERS.INITIAL);
    },
    /**
     * Handle typing, paste, or undo input.
     * Never dispatches mid-sentence during normal typing.
     * @param {{ blocks: BlockInput[], caret?: CaretInput | null, kind?: 'typing' | 'paste' | 'undo' }} params
     */
    onInput({ blocks, caret = null, kind = "typing" }) {
      if (disposed) return;
      clearCursorExitTimer();
      const prevCaretNodeId = activeCaret?.nodeId ?? null;
      const prevBlockCount = latestBlocks.length;
      syncBlockStates(blocks, caret, kind === "typing");
      if (kind === "paste" || kind === "undo") {
        scheduleSealed(latestBlocks, WRITING_MODE_TRIGGERS.PASTE_UNDO, timings.pasteUndoMs);
        return;
      }
      if (caret) {
        const caretIdx = latestBlocks.findIndex((b) => b.nodeId === caret.nodeId);
        const block = caretIdx >= 0 ? latestBlocks[caretIdx] : null;
        if (block && endsWithCompletedSentenceBoundary(block.text, caret.offset)) {
          scheduleSealed(latestBlocks, WRITING_MODE_TRIGGERS.PUNCTUATION_SPACE, timings.punctuationSpaceMs);
          return;
        }
        if (caret.offset === 0 && caretIdx > 0 && (latestBlocks.length > prevBlockCount || prevCaretNodeId !== null && prevCaretNodeId !== caret.nodeId)) {
          const prevBlock = latestBlocks[caretIdx - 1];
          if (prevBlock && endsWithTerminalPunctuation(prevBlock.text)) {
            scheduleSealed(latestBlocks, WRITING_MODE_TRIGGERS.PUNCTUATION_SPACE, timings.punctuationSpaceMs);
            return;
          }
        }
        clearDispatchTimer();
      }
    },
    /**
     * Handle caret movement. If the caret exits an edited sentence with >= 3 words,
     * schedules a sealed batch after `cursorExitDwellMs` (400 ms).
     * @param {{ blocks?: BlockInput[], caret: CaretInput | null }} params
     */
    onCursorMove({ blocks, caret }) {
      if (disposed) return;
      const nextBlocks = blocks ?? latestBlocks;
      const prevDirty = lastDirtySentence;
      syncBlockStates(nextBlocks, caret, false);
      if (!prevDirty) return;
      const stillInDirty = caret !== null && caret.nodeId === prevDirty.nodeId && (() => {
        const entries = sentenceStatesByNode.get(prevDirty.nodeId) ?? [];
        const active = findSentenceAtOffset(entries, caret.offset);
        return active !== null && active.index === prevDirty.sentenceIndex;
      })();
      const exitKey = `${prevDirty.nodeId}:${prevDirty.sentenceIndex}`;
      if (stillInDirty) {
        if (pendingExitKey === exitKey) clearCursorExitTimer();
        return;
      }
      if (countWords(prevDirty.text) < timings.cursorExitMinWords) {
        return;
      }
      clearCursorExitTimer();
      pendingExitKey = exitKey;
      const snapshot = latestBlocks.map((b) => ({ ...b }));
      cursorExitTimer = setTimeout(() => {
        cursorExitTimer = null;
        pendingExitKey = null;
        void dispatchSealed(snapshot, WRITING_MODE_TRIGGERS.CURSOR_EXIT);
      }, timings.cursorExitDwellMs);
      cursorExitTimer?.unref?.();
    },
    /**
     * Immediate (0 ms) sealed dispatch on explicit Save.
     * @param {{ blocks?: BlockInput[] }} [params]
     */
    onSave(params = {}) {
      if (disposed) return Promise.resolve(null);
      const nextBlocks = params.blocks ?? latestBlocks;
      syncBlockStates(nextBlocks, activeCaret, false);
      return dispatchSealed(latestBlocks, WRITING_MODE_TRIGGERS.SAVE_BLUR);
    },
    /**
     * Immediate (0 ms) sealed dispatch on editor blur (clears active paragraph so pills can appear).
     * @param {{ blocks?: BlockInput[] }} [params]
     */
    onBlur(params = {}) {
      if (disposed) return Promise.resolve(null);
      const nextBlocks = params.blocks ?? latestBlocks;
      syncBlockStates(nextBlocks, null, false);
      return dispatchSealed(latestBlocks, WRITING_MODE_TRIGGERS.SAVE_BLUR);
    },
    /** @returns {string | null} */
    getActiveParagraphId() {
      return activeParagraphId;
    },
    /** @param {string} nodeId @returns {SentenceStateEntry[]} */
    getSentenceStates(nodeId) {
      return (sentenceStatesByNode.get(nodeId) ?? []).map((e) => ({ ...e }));
    },
    /** @param {string} nodeId @returns {unknown} */
    getCachedOverlay(nodeId) {
      return cachedOverlayByNode.get(nodeId) ?? null;
    },
    /** @returns {number} */
    getReqSeq() {
      return reqSeq;
    },
    /** Clear all timers and abort any in-flight request. */
    dispose() {
      disposed = true;
      clearDispatchTimer();
      clearCursorExitTimer();
      abortInFlight();
    },
    /** Alias for dispose(). */
    destroy() {
      disposed = true;
      clearDispatchTimer();
      clearCursorExitTimer();
      abortInFlight();
    }
  };
}

// src/latex-mapper.ts
var NON_PROSE_ENVS = /* @__PURE__ */ new Set([
  "equation",
  "align",
  "gather",
  "table",
  "figure",
  "tikzpicture",
  "lstlisting",
  "verbatim",
  "minted"
]);
var INLINE_UNWRAP_CMDS = /* @__PURE__ */ new Set([
  "textbf",
  "emph",
  "textit",
  "texttt",
  "underline",
  "textrm",
  "textsf",
  "textsc"
]);
var CITE_CMDS = /* @__PURE__ */ new Set(["cite", "citep", "citet", "citeauthor", "citeyear", "parencite", "textcite"]);
var SECTION_CMDS = /* @__PURE__ */ new Set([
  "part",
  "chapter",
  "section",
  "subsection",
  "subsubsection",
  "paragraph"
]);
var SKIP_ARG_CMDS = /* @__PURE__ */ new Set([
  "label",
  "index",
  "vspace",
  "hspace",
  "bibliography",
  "bibliographystyle",
  "addbibresource",
  "usepackage",
  "documentclass"
]);
function slugifySection(heading, fallbackIdx) {
  const slug = heading.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  return slug ? `sec-${slug}` : `sec-${fallbackIdx}`;
}
function mapCleanRangeToSource(paragraph, cleanStart, cleanEnd) {
  const len = paragraph.startOffsets.length;
  if (len === 0 || cleanEnd <= cleanStart) {
    return { sourceStart: paragraph.sourceStart, sourceEnd: paragraph.sourceStart };
  }
  const sIdx = Math.max(0, Math.min(len - 1, cleanStart));
  const eIdx = Math.max(sIdx, Math.min(len - 1, cleanEnd - 1));
  return {
    sourceStart: paragraph.startOffsets[sIdx],
    sourceEnd: paragraph.endOffsets[eIdx]
  };
}
function mapSourceOffsetToCaret(paragraphs, sourceOffset) {
  for (const p of paragraphs) {
    if (sourceOffset < p.sourceStart || sourceOffset > p.sourceEnd) continue;
    const len = p.startOffsets.length;
    if (len === 0) return { nodeId: p.nodeId, offset: 0 };
    for (let i = 0; i < len; i += 1) {
      if (sourceOffset <= p.startOffsets[i]) {
        return { nodeId: p.nodeId, offset: i };
      }
      if (sourceOffset < p.endOffsets[i]) {
        return { nodeId: p.nodeId, offset: i + 1 };
      }
    }
    return { nodeId: p.nodeId, offset: len };
  }
  return null;
}
var ParagraphBuilder = class {
  constructor() {
    this.chars = [];
    this.starts = [];
    this.ends = [];
    this.lastWasSpace = true;
  }
  pushChar(ch, srcStart, srcEnd) {
    const isSpace = /\s/.test(ch);
    if (isSpace) {
      if (this.lastWasSpace) return;
      this.chars.push(" ");
      this.starts.push(srcStart);
      this.ends.push(srcEnd);
      this.lastWasSpace = true;
      return;
    }
    this.chars.push(ch);
    this.starts.push(srcStart);
    this.ends.push(srcEnd);
    this.lastWasSpace = false;
  }
  pushToken(token, srcStart, srcEnd) {
    for (let i = 0; i < token.length; i += 1) {
      this.pushChar(token[i], srcStart, srcEnd);
    }
  }
  isEmpty() {
    return this.chars.length === 0 || this.chars.length === 1 && this.chars[0] === " ";
  }
  flush(nodeId, sectionId, sectionHeading, requireTrailingSpace = false) {
    while (this.chars.length > 0 && this.chars[this.chars.length - 1] === " ") {
      this.chars.pop();
      this.starts.pop();
      this.ends.pop();
    }
    let lead = 0;
    while (lead < this.chars.length && this.chars[lead] === " ") {
      lead += 1;
    }
    if (lead > 0) {
      this.chars.splice(0, lead);
      this.starts.splice(0, lead);
      this.ends.splice(0, lead);
    }
    if (this.chars.length === 0) {
      this.reset();
      return null;
    }
    const text = this.chars.join("");
    const startOffsets = this.starts.slice();
    const endOffsets = this.ends.slice();
    const sourceStart = startOffsets[0];
    const sourceEnd = endOffsets[endOffsets.length - 1];
    const split = splitCompletedSentences(text, { requireTrailingSpace });
    const sentences = [];
    let idx = 0;
    for (const s of split.completed) {
      const range = mapCleanRangeToSource({ startOffsets, endOffsets, sourceStart, sourceEnd }, s.start, s.end);
      sentences.push({
        index: idx++,
        text: s.text,
        cleanStart: s.start,
        cleanEnd: s.end,
        sourceStart: range.sourceStart,
        sourceEnd: range.sourceEnd,
        completed: true
      });
    }
    if (split.incomplete) {
      const s = split.incomplete;
      const range = mapCleanRangeToSource({ startOffsets, endOffsets, sourceStart, sourceEnd }, s.start, s.end);
      sentences.push({
        index: idx++,
        text: s.text,
        cleanStart: s.start,
        cleanEnd: s.end,
        sourceStart: range.sourceStart,
        sourceEnd: range.sourceEnd,
        completed: false
      });
    }
    this.reset();
    return {
      nodeId,
      sectionId,
      sectionHeading,
      text,
      sourceStart,
      sourceEnd,
      startOffsets,
      endOffsets,
      sentences
    };
  }
  reset() {
    this.chars = [];
    this.starts = [];
    this.ends = [];
    this.lastWasSpace = true;
  }
};
function findMatchingDelimiter(src, openIdx, openCh, closeCh) {
  if (src[openIdx] !== openCh) return -1;
  let depth = 0;
  let i = openIdx;
  while (i < src.length) {
    const ch = src[i];
    if (ch === "\\") {
      i += 2;
      continue;
    }
    if (ch === "%") {
      const nl = src.indexOf("\n", i);
      if (nl === -1) return -1;
      i = nl + 1;
      continue;
    }
    if (ch === openCh) {
      depth += 1;
    } else if (ch === closeCh) {
      depth -= 1;
      if (depth === 0) return i;
    }
    i += 1;
  }
  return -1;
}
function skipCmdSpaces(src, idx, end) {
  let i = idx;
  while (i < end && (src[i] === " " || src[i] === "	")) i += 1;
  return i;
}
function findLatexDocumentBounds(src) {
  const beginRe = /\\begin\s*\{document\}/g;
  let bodyStart = 0;
  let m;
  while ((m = beginRe.exec(src)) !== null) {
    if (!isPositionCommented(src, m.index)) {
      bodyStart = m.index + m[0].length;
      break;
    }
  }
  let bodyEnd = src.length;
  const endRe = /\\end\s*\{document\}/g;
  endRe.lastIndex = bodyStart;
  while ((m = endRe.exec(src)) !== null) {
    if (!isPositionCommented(src, m.index)) {
      bodyEnd = m.index;
      break;
    }
  }
  return { start: bodyStart, end: bodyEnd };
}
function isPositionCommented(src, pos) {
  const lineStart = src.lastIndexOf("\n", pos - 1) + 1;
  for (let i = lineStart; i < pos; i += 1) {
    if (src[i] === "%") {
      let bs = 0;
      let j = i - 1;
      while (j >= lineStart && src[j] === "\\") {
        bs += 1;
        j -= 1;
      }
      if (bs % 2 === 0) return true;
    }
  }
  return false;
}
function cleanLatexHeadingText(raw) {
  return raw.replace(/\\(?:textbf|emph|textit|texttt|underline|textrm|textsf|textsc)\s*\{([^{}]*)\}/g, "$1").replace(/~/g, " ").replace(/\\%/g, "%").replace(/\s+/g, " ").trim();
}
function mapLatexDocument(src) {
  const { start: docStart, end: docEnd } = findLatexDocumentBounds(src);
  const paragraphs = [];
  const builder = new ParagraphBuilder();
  let sectionCount = 0;
  let sectionId = "doc";
  let sectionHeading = "";
  const flushParagraph = () => {
    const p = builder.flush(`p-${paragraphs.length}`, sectionId, sectionHeading);
    if (p) paragraphs.push(p);
  };
  const walk = (rangeStart, rangeEnd, inlineOnly) => {
    let i = rangeStart;
    while (i < rangeEnd) {
      const ch = src[i];
      if (ch === "%") {
        const nl = src.indexOf("\n", i);
        if (nl === -1 || nl >= rangeEnd) break;
        i = nl;
        continue;
      }
      if (ch === "\n" || ch === "\r") {
        let j = i;
        let newlines = 0;
        while (j < rangeEnd) {
          if (src[j] === "\r") {
            j += 1;
          } else if (src[j] === "\n") {
            newlines += 1;
            j += 1;
          } else if (src[j] === " " || src[j] === "	") {
            j += 1;
          } else if (src[j] === "%") {
            const nl = src.indexOf("\n", j);
            j = nl === -1 || nl >= rangeEnd ? rangeEnd : nl + 1;
          } else {
            break;
          }
        }
        if (!inlineOnly && newlines >= 2) {
          flushParagraph();
        } else {
          builder.pushChar(" ", i, j);
        }
        i = j;
        continue;
      }
      if (ch === "$" && i + 1 < rangeEnd && src[i + 1] === "$") {
        const close = src.indexOf("$$", i + 2);
        if (!inlineOnly) flushParagraph();
        if (close === -1 || close >= rangeEnd) {
          i = rangeEnd;
        } else {
          i = close + 2;
        }
        continue;
      }
      if (ch === "$") {
        let close = i + 1;
        while (close < rangeEnd) {
          if (src[close] === "\\") {
            close += 2;
            continue;
          }
          if (src[close] === "$") break;
          close += 1;
        }
        if (close < rangeEnd && src[close] === "$") {
          const inner = src.slice(i + 1, close).replace(/\s+/g, " ").trim();
          if (inner) {
            builder.pushToken(inner, i, close + 1);
          }
          i = close + 1;
          continue;
        }
        i += 1;
        continue;
      }
      if (ch === "~") {
        builder.pushChar(" ", i, i + 1);
        i += 1;
        continue;
      }
      if (ch === "\\") {
        if (i + 1 >= rangeEnd) {
          i += 1;
          continue;
        }
        const next = src[i + 1];
        if (next === "[") {
          const close = src.indexOf("\\]", i + 2);
          if (!inlineOnly) flushParagraph();
          i = close === -1 || close >= rangeEnd ? rangeEnd : close + 2;
          continue;
        }
        if (next === "(") {
          const close = src.indexOf("\\)", i + 2);
          if (close !== -1 && close < rangeEnd) {
            const inner = src.slice(i + 2, close).replace(/\s+/g, " ").trim();
            if (inner) builder.pushToken(inner, i, close + 2);
            i = close + 2;
          } else {
            i += 2;
          }
          continue;
        }
        if ("%$&_#{}".includes(next)) {
          builder.pushChar(next, i, i + 2);
          i += 2;
          continue;
        }
        if (next === "\\" || next === " " || next === "," || next === ";" || next === ":") {
          builder.pushChar(" ", i, i + 2);
          i += 2;
          continue;
        }
        if (/[A-Za-z]/.test(next)) {
          let cmdEnd = i + 1;
          while (cmdEnd < rangeEnd && /[A-Za-z]/.test(src[cmdEnd])) cmdEnd += 1;
          const cmdName = src.slice(i + 1, cmdEnd);
          let afterCmd = cmdEnd;
          if (afterCmd < rangeEnd && src[afterCmd] === "*") afterCmd += 1;
          if (cmdName === "par") {
            if (!inlineOnly) flushParagraph();
            i = afterCmd;
            continue;
          }
          if (cmdName === "begin") {
            const argStart = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (argStart < rangeEnd && src[argStart] === "{") {
              const argClose = findMatchingDelimiter(src, argStart, "{", "}");
              if (argClose !== -1 && argClose < rangeEnd) {
                const rawEnv = src.slice(argStart + 1, argClose).trim();
                const baseEnv = rawEnv.endsWith("*") ? rawEnv.slice(0, -1) : rawEnv;
                if (NON_PROSE_ENVS.has(baseEnv)) {
                  if (!inlineOnly) flushParagraph();
                  const endTag = `\\end{${rawEnv}}`;
                  const endPos = src.indexOf(endTag, argClose + 1);
                  i = endPos === -1 || endPos >= rangeEnd ? rangeEnd : endPos + endTag.length;
                  continue;
                }
                if (!inlineOnly) flushParagraph();
                let nextPos = argClose + 1;
                const optStart = skipCmdSpaces(src, nextPos, rangeEnd);
                if (optStart < rangeEnd && src[optStart] === "[") {
                  const optClose = findMatchingDelimiter(src, optStart, "[", "]");
                  if (optClose !== -1 && optClose < rangeEnd) nextPos = optClose + 1;
                }
                i = nextPos;
                continue;
              }
            }
          }
          if (cmdName === "end") {
            const argStart = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (argStart < rangeEnd && src[argStart] === "{") {
              const argClose = findMatchingDelimiter(src, argStart, "{", "}");
              if (argClose !== -1 && argClose < rangeEnd) {
                if (!inlineOnly) flushParagraph();
                i = argClose + 1;
                continue;
              }
            }
          }
          if (SECTION_CMDS.has(cmdName)) {
            if (!inlineOnly) flushParagraph();
            let pos = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (pos < rangeEnd && src[pos] === "[") {
              const optClose = findMatchingDelimiter(src, pos, "[", "]");
              if (optClose !== -1 && optClose < rangeEnd) {
                pos = skipCmdSpaces(src, optClose + 1, rangeEnd);
              }
            }
            if (pos < rangeEnd && src[pos] === "{") {
              const closeBrace = findMatchingDelimiter(src, pos, "{", "}");
              if (closeBrace !== -1 && closeBrace < rangeEnd) {
                sectionCount += 1;
                sectionHeading = cleanLatexHeadingText(src.slice(pos + 1, closeBrace));
                sectionId = slugifySection(sectionHeading, sectionCount);
                i = closeBrace + 1;
                continue;
              }
            }
            i = afterCmd;
            continue;
          }
          if (INLINE_UNWRAP_CMDS.has(cmdName)) {
            const argStart = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (argStart < rangeEnd && src[argStart] === "{") {
              const argClose = findMatchingDelimiter(src, argStart, "{", "}");
              if (argClose !== -1 && argClose < rangeEnd) {
                walk(argStart + 1, argClose, true);
                i = argClose + 1;
                continue;
              }
            }
            i = afterCmd;
            continue;
          }
          if (CITE_CMDS.has(cmdName)) {
            let pos = skipCmdSpaces(src, afterCmd, rangeEnd);
            while (pos < rangeEnd && src[pos] === "[") {
              const optClose = findMatchingDelimiter(src, pos, "[", "]");
              if (optClose === -1 || optClose >= rangeEnd) break;
              pos = skipCmdSpaces(src, optClose + 1, rangeEnd);
            }
            if (pos < rangeEnd && src[pos] === "{") {
              const argClose = findMatchingDelimiter(src, pos, "{", "}");
              if (argClose !== -1 && argClose < rangeEnd) {
                const rawKeys = src.slice(pos + 1, argClose).replace(/\s+/g, " ").trim();
                const citeText = rawKeys ? `(${rawKeys})` : "(cite)";
                builder.pushToken(citeText, i, argClose + 1);
                i = argClose + 1;
                continue;
              }
            }
            i = afterCmd;
            continue;
          }
          if (cmdName === "ref" || cmdName === "eqref" || cmdName === "autoref" || cmdName === "cref" || cmdName === "Cref") {
            const argStart = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (argStart < rangeEnd && src[argStart] === "{") {
              const argClose = findMatchingDelimiter(src, argStart, "{", "}");
              if (argClose !== -1 && argClose < rangeEnd) {
                const token = cmdName === "eqref" ? "(1)" : "1";
                builder.pushToken(token, i, argClose + 1);
                i = argClose + 1;
                continue;
              }
            }
            i = afterCmd;
            continue;
          }
          if (SKIP_ARG_CMDS.has(cmdName)) {
            let pos = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (pos < rangeEnd && src[pos] === "[") {
              const optClose = findMatchingDelimiter(src, pos, "[", "]");
              if (optClose !== -1 && optClose < rangeEnd) {
                pos = skipCmdSpaces(src, optClose + 1, rangeEnd);
              }
            }
            if (pos < rangeEnd && src[pos] === "{") {
              const argClose = findMatchingDelimiter(src, pos, "{", "}");
              if (argClose !== -1 && argClose < rangeEnd) {
                i = argClose + 1;
                continue;
              }
            }
            i = afterCmd;
            continue;
          }
          if (cmdName === "item") {
            if (!inlineOnly) flushParagraph();
            let pos = skipCmdSpaces(src, afterCmd, rangeEnd);
            if (pos < rangeEnd && src[pos] === "[") {
              const optClose = findMatchingDelimiter(src, pos, "[", "]");
              if (optClose !== -1 && optClose < rangeEnd) pos = optClose + 1;
            }
            i = pos;
            continue;
          }
          i = afterCmd;
          continue;
        }
        i += 2;
        continue;
      }
      if (ch === "{" || ch === "}") {
        i += 1;
        continue;
      }
      builder.pushChar(ch, i, i + 1);
      i += 1;
    }
  };
  walk(docStart, docEnd, false);
  flushParagraph();
  return buildMappedDocument("latex", paragraphs);
}
function mapMarkdownDocument(src) {
  const paragraphs = [];
  const builder = new ParagraphBuilder();
  let sectionCount = 0;
  let sectionId = "doc";
  let sectionHeading = "";
  const flushParagraph = () => {
    const p = builder.flush(`p-${paragraphs.length}`, sectionId, sectionHeading);
    if (p) paragraphs.push(p);
  };
  const lines = [];
  let offset = 0;
  while (offset <= src.length) {
    const nl = src.indexOf("\n", offset);
    if (nl === -1) {
      lines.push({ text: src.slice(offset), start: offset, end: src.length });
      break;
    }
    const lineText = src.slice(offset, nl).replace(/\r$/, "");
    lines.push({ text: lineText, start: offset, end: nl });
    offset = nl + 1;
  }
  let idx = 0;
  if (lines.length > 0 && lines[0].text.trim() === "---") {
    let closeLine = -1;
    for (let k = 1; k < lines.length; k += 1) {
      const t = lines[k].text.trim();
      if (t === "---" || t === "...") {
        closeLine = k;
        break;
      }
    }
    if (closeLine !== -1) {
      idx = closeLine + 1;
    }
  }
  let inFence = null;
  let inDisplayMath = false;
  for (; idx < lines.length; idx += 1) {
    const line = lines[idx];
    const trimmed = line.text.trim();
    const fenceMatch = /^(`{3,}|~{3,})/.exec(trimmed);
    if (fenceMatch) {
      flushParagraph();
      const marker = fenceMatch[1][0];
      if (inFence === null) {
        inFence = marker;
      } else if (inFence === marker) {
        inFence = null;
      }
      continue;
    }
    if (inFence !== null) continue;
    if (trimmed.startsWith("$$")) {
      flushParagraph();
      if (trimmed.length > 2 && trimmed.endsWith("$$")) {
        continue;
      }
      inDisplayMath = !inDisplayMath;
      continue;
    }
    if (inDisplayMath) continue;
    if (trimmed.length === 0) {
      flushParagraph();
      continue;
    }
    if (trimmed.startsWith("|") || /^:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+$/.test(trimmed)) {
      flushParagraph();
      continue;
    }
    const headingMatch = /^(#{1,6})\s+(.+?)\s*#*$/.exec(trimmed);
    if (headingMatch) {
      flushParagraph();
      sectionCount += 1;
      sectionHeading = headingMatch[2].trim();
      sectionId = slugifySection(sectionHeading, sectionCount);
      continue;
    }
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      flushParagraph();
      continue;
    }
    if (!builder.isEmpty()) {
      builder.pushChar(" ", line.start > 0 ? line.start - 1 : line.start, line.start);
    }
    for (let c = 0; c < line.text.length; c += 1) {
      builder.pushChar(line.text[c], line.start + c, line.start + c + 1);
    }
  }
  flushParagraph();
  return buildMappedDocument("markdown", paragraphs);
}
function buildMappedDocument(languageId, paragraphs) {
  const blocks = [];
  const textById = /* @__PURE__ */ new Map();
  const sectionTitleById = /* @__PURE__ */ new Map();
  for (const p of paragraphs) {
    blocks.push({
      nodeId: p.nodeId,
      text: p.text,
      sectionId: p.sectionId,
      sectionHeading: p.sectionHeading
    });
    textById.set(p.nodeId, p.text);
    if (p.sectionHeading) {
      sectionTitleById.set(p.nodeId, p.sectionHeading);
    }
  }
  return {
    languageId,
    paragraphs,
    blocks,
    textById,
    sectionTitleById
  };
}
function mapDocumentText(src, languageId) {
  return languageId === "latex" ? mapLatexDocument(src) : mapMarkdownDocument(src);
}

// src/decorations.ts
function hexToTranslucentRgba(hex, alpha = 0.14) {
  const clean = hex.replace(/^#/, "");
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) {
    return `rgba(119, 119, 119, ${alpha})`;
  }
  const r = Number.parseInt(clean.slice(0, 2), 16);
  const g = Number.parseInt(clean.slice(2, 4), 16);
  const b = Number.parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}
function resolveSentenceRole(paragraph, sentenceIndex, signals) {
  const sentNodeId = `${paragraph.nodeId}::s${sentenceIndex}`;
  for (const sig of signals) {
    if (!sig || sig.kind !== "move" || sig.node_id !== sentNodeId) continue;
    const val = sig.value && typeof sig.value === "object" && !Array.isArray(sig.value) ? sig.value : null;
    const rawRole = val ? val.role ?? val.move ?? val.label : sig.value;
    const role = getRoleSpec(rawRole);
    if (role) {
      return { role, tier: formatConfidenceTier(sig.confidence) };
    }
  }
  const paraRole = extractParagraphRole(paragraph.nodeId, signals);
  if (!paraRole) return null;
  const paraSig = signals.find((s) => s && s.kind === "move" && s.node_id === paragraph.nodeId);
  return { role: paraRole, tier: formatConfidenceTier(paraSig?.confidence) };
}
function computeDecorationPlan(snapshot, opts) {
  const roleSpansBySlug = /* @__PURE__ */ new Map();
  for (const spec of ROLE_SPECS) {
    roleSpansBySlug.set(spec.cssSlug, []);
  }
  const guidingNotes = [];
  if (!opts.overlaysEnabled || snapshot.signals.length === 0) {
    return { roleSpansBySlug, guidingNotes };
  }
  const { mapped, signals, sourcesAttached, activeParagraphId, sentenceStatesByNode } = snapshot;
  for (const paragraph of mapped.paragraphs) {
    const states = sentenceStatesByNode.get(paragraph.nodeId) ?? [];
    for (const st of states) {
      if (!st.completed || st.state !== SENTENCE_STATES.SCORED) continue;
      const resolved = resolveSentenceRole(paragraph, st.index, signals);
      if (!resolved) continue;
      const range = mapCleanRangeToSource(paragraph, st.start, st.end);
      if (range.sourceEnd <= range.sourceStart) continue;
      const bucket = roleSpansBySlug.get(resolved.role.cssSlug);
      if (!bucket) continue;
      bucket.push({
        roleSlug: resolved.role.cssSlug,
        roleLabel: resolved.role.short,
        sourceStart: range.sourceStart,
        sourceEnd: range.sourceEnd,
        hoverText: `${resolved.role.label} (${resolved.tier} confidence) \u2014 ${resolved.role.description}`
      });
    }
    if (activeParagraphId && paragraph.nodeId === activeParagraphId) {
      continue;
    }
    const hasCompletedSentence = states.some((st) => st.completed && st.state === SENTENCE_STATES.SCORED);
    if (!hasCompletedSentence) {
      continue;
    }
    const note = selectParagraphGuidingNote(paragraph.nodeId, signals, {
      sourcesAttached,
      suppressedPairKeys: opts.suppressedPairKeys,
      textById: mapped.textById,
      sectionTitleById: mapped.sectionTitleById
    });
    if (!note) continue;
    guidingNotes.push({
      nodeId: paragraph.nodeId,
      sourceStart: paragraph.sourceEnd,
      sourceEnd: paragraph.sourceEnd,
      pillLabel: `\u2022 ${note.pillLabel}`,
      hoverText: `${note.title} (${note.tier})

${note.summary}

${note.peerLabel}: ${note.peerText}`,
      note
    });
  }
  return { roleSpansBySlug, guidingNotes };
}
var WorkbenchDecorationManager = class {
  constructor() {
    this.roleTypes = /* @__PURE__ */ new Map();
    for (const spec of ROLE_SPECS) {
      const decType = vscode.window.createTextEditorDecorationType({
        backgroundColor: hexToTranslucentRgba(spec.color, 0.14),
        borderRadius: "2px"
        // Explicitly no border or outline (0 px reflow, D-218 zero dashed boxes)
      });
      this.roleTypes.set(spec.cssSlug, decType);
    }
    this.noteMarkerType = vscode.window.createTextEditorDecorationType({
      isWholeLine: false,
      rangeBehavior: vscode.DecorationRangeBehavior.ClosedClosed
    });
  }
  apply(editor, plan) {
    const doc = editor.document;
    for (const [slug, decType] of this.roleTypes.entries()) {
      const spans = plan.roleSpansBySlug.get(slug) ?? [];
      const options = spans.map((sp) => ({
        range: new vscode.Range(doc.positionAt(sp.sourceStart), doc.positionAt(sp.sourceEnd)),
        hoverMessage: new vscode.MarkdownString(sp.hoverText)
      }));
      editor.setDecorations(decType, options);
    }
    const noteOptions = plan.guidingNotes.map((marker) => {
      const pos = doc.positionAt(marker.sourceEnd);
      return {
        range: new vscode.Range(pos, pos),
        hoverMessage: new vscode.MarkdownString(marker.hoverText),
        renderOptions: {
          after: {
            contentText: `  ${marker.pillLabel}`,
            color: new vscode.ThemeColor("descriptionForeground"),
            margin: "0 0 0 8px"
          }
        }
      };
    });
    editor.setDecorations(this.noteMarkerType, noteOptions);
  }
  clear(editor) {
    for (const decType of this.roleTypes.values()) {
      editor.setDecorations(decType, []);
    }
    editor.setDecorations(this.noteMarkerType, []);
  }
  dispose() {
    for (const decType of this.roleTypes.values()) {
      decType.dispose();
    }
    this.roleTypes.clear();
    this.noteMarkerType.dispose();
  }
};

// src/proposals.ts
var vscode2 = __toESM(require("vscode"));
var PROPOSAL_PREVIEW_SCHEME = "stw-proposal-preview";
async function prepareSelectionProposal(params) {
  if (!params.proposalsEnabled) {
    return { status: "disabled" };
  }
  if (!params.selection || !params.selection.selectedText.trim()) {
    return { status: "no_selection" };
  }
  const res = await params.client.requestProposals(
    {
      node_id: params.selection.nodeId,
      selected_text: params.selection.selectedText,
      context_text: params.selection.contextText,
      language_id: params.selection.languageId
    },
    params.signal
  );
  if (res.candidates.length === 0) {
    return { status: "no_candidates" };
  }
  return {
    status: "preview_ready",
    originalText: params.selection.selectedText,
    candidate: res.candidates[0],
    applied: false
  };
}
var ProposalDiffContentProvider = class {
  constructor() {
    this.contents = /* @__PURE__ */ new Map();
    this.emitter = new vscode2.EventEmitter();
    this.onDidChange = this.emitter.event;
  }
  setContent(uri, text) {
    this.contents.set(uri.toString(), text);
    this.emitter.fire(uri);
  }
  provideTextDocumentContent(uri) {
    return this.contents.get(uri.toString()) ?? "";
  }
  dispose() {
    this.contents.clear();
    this.emitter.dispose();
  }
};
async function runProposeRewriteCommand(params) {
  const { editor, proposalsEnabled, client, diffProvider } = params;
  if (!proposalsEnabled) {
    void vscode2.window.showInformationMessage(
      'Rewrite proposals are opt-in and currently off. Enable "semanticTextWorkbench.proposalsEnabled" in Settings to use Mod+Shift+P.'
    );
    return { status: "disabled" };
  }
  if (!editor || editor.selection.isEmpty) {
    void vscode2.window.showInformationMessage(
      "Select a passage in a .tex or .md file before requesting a rewrite proposal."
    );
    return { status: "no_selection" };
  }
  const lang = editor.document.languageId;
  if (lang !== "latex" && lang !== "markdown") {
    return { status: "no_selection" };
  }
  const targetSelection = editor.selection;
  const selectedText = editor.document.getText(targetSelection);
  if (!selectedText.trim()) {
    return { status: "no_selection" };
  }
  const fullText = editor.document.getText();
  const mapped = mapDocumentText(fullText, lang);
  const startOffset = editor.document.offsetAt(targetSelection.start);
  const caret = mapSourceOffsetToCaret(mapped.paragraphs, startOffset);
  const nodeId = caret?.nodeId ?? "p-0";
  const contextText = mapped.textById.get(nodeId) ?? selectedText;
  const outcome = await prepareSelectionProposal({
    proposalsEnabled,
    selection: {
      selectedText,
      contextText,
      nodeId,
      languageId: lang
    },
    client
  });
  if (outcome.status !== "preview_ready") {
    if (outcome.status === "no_candidates") {
      void vscode2.window.showInformationMessage("No rewrite candidates returned by the local server.");
    }
    return outcome;
  }
  const stamp = Date.now();
  const origUri = vscode2.Uri.parse(`${PROPOSAL_PREVIEW_SCHEME}:/original-${stamp}.txt`);
  const propUri = vscode2.Uri.parse(`${PROPOSAL_PREVIEW_SCHEME}:/proposed-${stamp}.txt`);
  diffProvider.setContent(origUri, outcome.originalText);
  diffProvider.setContent(propUri, outcome.candidate.text);
  await vscode2.commands.executeCommand(
    "vscode.diff",
    origUri,
    propUri,
    "Semantic Text Workbench: Proposed Rewrite (Preview)"
  );
  const choice = await vscode2.window.showInformationMessage(
    "Apply proposed rewrite to the selected passage?",
    { modal: false },
    "Apply Proposal",
    "Dismiss"
  );
  if (choice === "Apply Proposal") {
    const ok = await editor.edit((editBuilder) => {
      editBuilder.replace(targetSelection, outcome.candidate.text);
    });
    if (ok) {
      return {
        status: "applied",
        originalText: outcome.originalText,
        candidate: outcome.candidate,
        applied: true
      };
    }
  }
  return {
    status: "dismissed",
    originalText: outcome.originalText,
    candidate: outcome.candidate,
    applied: false
  };
}

// src/sidebar-view.ts
var import_node_crypto = require("node:crypto");
var SIDEBAR_VIEW_ID = "semanticTextWorkbench.sidebar";
var SUPPRESSION_STORAGE_KEY = "semanticTextWorkbench.suppressedPairs.v1";
var SuppressionStore = class {
  constructor(state) {
    this.state = state;
    this.keys = /* @__PURE__ */ new Set();
    const saved = this.state.get(SUPPRESSION_STORAGE_KEY, []);
    if (Array.isArray(saved)) {
      for (const k of saved) {
        if (typeof k === "string" && k) this.keys.add(k);
      }
    }
  }
  getAll() {
    return new Set(this.keys);
  }
  hasPair(first, second) {
    const key = makePairKey(first, second);
    return key ? this.keys.has(key) : false;
  }
  async markIntentional(first, second) {
    const key = makePairKey(first, second);
    if (!key) return null;
    this.keys.add(key);
    await this.state.update(SUPPRESSION_STORAGE_KEY, Array.from(this.keys));
    return key;
  }
  async clearAll() {
    this.keys.clear();
    await this.state.update(SUPPRESSION_STORAGE_KEY, []);
  }
};
function buildLlmContextExport(data) {
  const issues = extractAllIssues(data.signals, {
    sourcesAttached: data.sourcesAttached,
    suppressedPairKeys: data.suppressedPairKeys,
    textById: data.textById,
    sectionTitleById: data.sectionTitleById
  });
  const sources = extractSourceItems(data.signals, data.sourcesAttached);
  return {
    schema: "stw.signal/v2",
    exported_at: (/* @__PURE__ */ new Date()).toISOString(),
    document: data.documentLabel ?? "active-document",
    sources_attached: data.sourcesAttached,
    provenance: {
      basis: "LLM-built provisional",
      expert_count: 0
    },
    issues: issues.map((item) => ({
      kind: item.kind,
      node_id: item.nodeId,
      title: sanitizeObjectiveText(item.title) || item.title,
      tier: item.tier,
      summary: sanitizeObjectiveText(item.summary) || item.summary,
      passage: item.currentText,
      peer_label: item.peerLabel,
      peer_text: item.peerText
    })),
    sources: sources.map((src) => ({
      fact_id: src.factId,
      node_id: src.nodeId,
      tier: src.tier,
      overlap: src.overlapLabel,
      fact_text: src.factText
    }))
  };
}
function escapeHtml(raw) {
  return raw.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}
function renderSidebarHtml(data, nonce) {
  const issues = extractAllIssues(data.signals, {
    sourcesAttached: data.sourcesAttached,
    suppressedPairKeys: data.suppressedPairKeys,
    textById: data.textById,
    sectionTitleById: data.sectionTitleById
  });
  const sources = extractSourceItems(data.signals, data.sourcesAttached);
  const legend = getLegendSpec();
  const exportPayload = JSON.stringify(buildLlmContextExport(data), null, 2);
  let activeTab = data.activeTab ?? "issues";
  if (activeTab === "sources" && !data.sourcesAttached) {
    activeTab = "issues";
  }
  const tabsHtml = [
    `<button type="button" class="stw-tab${activeTab === "issues" ? " is-active" : ""}" data-tab="issues" role="tab" aria-selected="${activeTab === "issues"}">${issues.length > 0 ? `Issues (${issues.length})` : "Issues"}</button>`,
    data.sourcesAttached ? `<button type="button" class="stw-tab${activeTab === "sources" ? " is-active" : ""}" data-tab="sources" role="tab" aria-selected="${activeTab === "sources"}">${sources.length > 0 ? `Sources (${sources.length})` : "Sources"}</button>` : "",
    `<button type="button" class="stw-tab${activeTab === "legend" ? " is-active" : ""}" data-tab="legend" role="tab" aria-selected="${activeTab === "legend"}">Legend</button>`,
    `<button type="button" class="stw-tab${activeTab === "export" ? " is-active" : ""}" data-tab="export" role="tab" aria-selected="${activeTab === "export"}">Export</button>`
  ].filter(Boolean).join("\n");
  const issuesBody = issues.length === 0 ? '<p class="stw-empty">No notes for completed paragraphs in this document.</p>' : issues.map(
    (item) => `
      <article class="stw-card" data-node-id="${escapeHtml(item.nodeId)}" data-note-kind="${escapeHtml(item.kind)}">
        <div class="stw-card-head">
          <span class="stw-card-title">${escapeHtml(item.title)}</span>
          <span class="stw-tier">${escapeHtml(item.tier)}</span>
        </div>
        <p class="stw-summary">${escapeHtml(item.summary)}</p>
        <div class="stw-peer-grid">
          ${item.currentText ? `<div class="stw-peer-box"><div class="stw-peer-label">This passage</div><p class="stw-peer-text">${escapeHtml(item.currentText)}</p></div>` : ""}
          <div class="stw-peer-box">
            <div class="stw-peer-label">${escapeHtml(item.peerLabel)}</div>
            <p class="stw-peer-text">${escapeHtml(item.peerText)}</p>
          </div>
        </div>
        <div class="stw-actions">
          <button type="button" class="stw-btn" data-action="mark-intentional" data-first="${escapeHtml(item.suppressionPair.first)}" data-second="${escapeHtml(item.suppressionPair.second)}">Mark intentional</button>
        </div>
      </article>`
  ).join("\n");
  const sourcesBody = !data.sourcesAttached ? "" : sources.length === 0 ? '<p class="stw-empty">Attached sources are active; no source notes apply yet.</p>' : sources.map(
    (src) => `
      <article class="stw-card" data-fact-id="${escapeHtml(src.factId)}">
        <div class="stw-card-head">
          <span class="stw-card-title">${escapeHtml(src.factId)}</span>
          <span class="stw-tier">${escapeHtml(src.overlapLabel)}</span>
        </div>
        <p class="stw-summary">${escapeHtml(src.summary)}</p>
        <p class="stw-peer-text">${escapeHtml(src.factText)}</p>
      </article>`
  ).join("\n");
  const legendRolesHtml = legend.roles.map(
    (role) => `
      <li class="stw-legend-item" data-role="${escapeHtml(role.cssSlug)}">
        <span class="stw-swatch" style="background:${escapeHtml(role.color)};" aria-hidden="true"></span>
        <div class="stw-legend-copy">
          <span class="stw-legend-name">${escapeHtml(role.short)}</span>
          <span class="stw-legend-desc">${escapeHtml(role.description)}</span>
        </div>
      </li>`
  ).join("\n");
  const legendMarksHtml = legend.marks.map(
    (mark) => `
      <li class="stw-legend-item">
        <span class="stw-mark-tag">${escapeHtml(mark.label)}</span>
        <span class="stw-legend-desc">${escapeHtml(mark.description)}</span>
      </li>`
  ).join("\n");
  const confKeyHtml = legend.confidenceKey.map((c) => `<span class="stw-conf-note">${escapeHtml(c.text)}</span>`).join("\n");
  const legendBody = `
    <section class="stw-legend-section">
      <h4 class="stw-legend-heading">${escapeHtml(legend.rolesTitle)}</h4>
      <div class="stw-conf-key">${confKeyHtml}</div>
      <ul class="stw-legend-list">${legendRolesHtml}</ul>
    </section>
    <section class="stw-legend-section">
      <h4 class="stw-legend-heading">${escapeHtml(legend.marksTitle)}</h4>
      <ul class="stw-legend-list">${legendMarksHtml}</ul>
    </section>`;
  const exportBody = `
    <div class="stw-export-panel">
      <p class="stw-summary">Structured stw.signal/v2 context for local LLM workflows.</p>
      <div class="stw-actions">
        <button type="button" class="stw-btn" data-action="copy-export">Copy JSON</button>
        <button type="button" class="stw-btn" data-action="save-export">Save JSON</button>
      </div>
      <pre class="stw-export-pre">${escapeHtml(exportPayload)}</pre>
    </div>`;
  const statusHtml = data.statusMessage ? `<div class="stw-status">${escapeHtml(data.statusMessage)}</div>` : "";
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'nonce-${escapeHtml(nonce)}';" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Semantic Text Workbench</title>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      font-size: 13px;
      line-height: 1.45;
      color: var(--vscode-foreground);
      background: var(--vscode-sideBar-background);
      margin: 0;
      padding: 10px 12px;
    }
    .stw-header { display: flex; flex-direction: column; gap: 6px; margin-bottom: 10px; }
    .stw-title { margin: 0; font-size: 13px; font-weight: 600; letter-spacing: 0.01em; }
    .stw-status { font-size: 12px; color: var(--vscode-descriptionForeground); }
    .stw-tabs { display: flex; gap: 4px; flex-wrap: wrap; border-bottom: 1px solid var(--vscode-panel-border); padding-bottom: 6px; margin-bottom: 10px; }
    .stw-tab {
      background: transparent;
      color: var(--vscode-foreground);
      border: 1px solid transparent;
      border-radius: 4px;
      padding: 4px 8px;
      font-size: 12px;
      cursor: pointer;
    }
    .stw-tab.is-active {
      background: var(--vscode-button-secondaryBackground);
      color: var(--vscode-button-secondaryForeground);
      font-weight: 600;
    }
    .stw-panel { display: none; }
    .stw-panel.is-active { display: block; }
    .stw-empty { color: var(--vscode-descriptionForeground); font-size: 12px; margin: 8px 0; }
    .stw-card {
      border: 1px solid var(--vscode-panel-border);
      border-radius: 6px;
      padding: 10px;
      margin-bottom: 10px;
      background: var(--vscode-editor-background);
    }
    .stw-card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }
    .stw-card-title { font-weight: 600; font-size: 12.5px; }
    .stw-tier { font-size: 11px; color: var(--vscode-descriptionForeground); padding: 1px 6px; border-radius: 10px; border: 1px solid var(--vscode-panel-border); }
    .stw-summary { margin: 0 0 8px 0; font-size: 12px; color: var(--vscode-foreground); }
    .stw-peer-grid { display: flex; flex-direction: column; gap: 6px; margin-bottom: 8px; }
    .stw-peer-box { background: var(--vscode-sideBar-background); border-radius: 4px; padding: 6px 8px; }
    .stw-peer-label { font-size: 11px; font-weight: 600; color: var(--vscode-descriptionForeground); margin-bottom: 2px; }
    .stw-peer-text { margin: 0; font-size: 12px; }
    .stw-actions { display: flex; gap: 6px; flex-wrap: wrap; }
    .stw-btn {
      background: var(--vscode-button-secondaryBackground);
      color: var(--vscode-button-secondaryForeground);
      border: none;
      border-radius: 4px;
      padding: 4px 10px;
      font-size: 12px;
      cursor: pointer;
    }
    .stw-legend-section { margin-bottom: 14px; }
    .stw-legend-heading { margin: 0 0 6px 0; font-size: 12px; font-weight: 600; }
    .stw-conf-key { display: flex; flex-direction: column; gap: 2px; margin-bottom: 8px; font-size: 11.5px; color: var(--vscode-descriptionForeground); }
    .stw-legend-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 6px; }
    .stw-legend-item { display: flex; align-items: flex-start; gap: 8px; font-size: 12px; }
    .stw-swatch { width: 10px; height: 10px; border-radius: 3px; flex: 0 0 auto; margin-top: 4px; }
    .stw-legend-copy { display: flex; flex-direction: column; gap: 1px; }
    .stw-legend-name { font-weight: 600; }
    .stw-legend-desc { color: var(--vscode-descriptionForeground); font-size: 11.5px; }
    .stw-mark-tag { font-size: 11px; padding: 1px 6px; border-radius: 3px; border: 1px solid var(--vscode-panel-border); white-space: nowrap; }
    .stw-export-pre {
      margin: 8px 0 0 0;
      padding: 8px;
      border-radius: 4px;
      background: var(--vscode-editor-background);
      border: 1px solid var(--vscode-panel-border);
      font-size: 11px;
      overflow-x: auto;
      max-height: 360px;
      white-space: pre-wrap;
      word-break: break-word;
    }
  </style>
</head>
<body>
  <header class="stw-header">
    <h3 class="stw-title">Workbench</h3>
    ${statusHtml}
  </header>
  <nav class="stw-tabs" role="tablist">${tabsHtml}</nav>
  <main>
    <section class="stw-panel${activeTab === "issues" ? " is-active" : ""}" data-panel="issues" role="tabpanel">${issuesBody}</section>
    ${data.sourcesAttached ? `<section class="stw-panel${activeTab === "sources" ? " is-active" : ""}" data-panel="sources" role="tabpanel">${sourcesBody}</section>` : ""}
    <section class="stw-panel${activeTab === "legend" ? " is-active" : ""}" data-panel="legend" role="tabpanel">${legendBody}</section>
    <section class="stw-panel${activeTab === "export" ? " is-active" : ""}" data-panel="export" role="tabpanel">${exportBody}</section>
  </main>
  <script nonce="${escapeHtml(nonce)}">
    (function () {
      const vscode = acquireVsCodeApi();
      document.addEventListener('click', (ev) => {
        const target = ev.target && ev.target.closest ? ev.target.closest('[data-tab], [data-action]') : null;
        if (!target) return;
        const tab = target.getAttribute('data-tab');
        if (tab) {
          vscode.postMessage({ type: 'selectTab', tab });
          return;
        }
        const action = target.getAttribute('data-action');
        if (action === 'mark-intentional') {
          vscode.postMessage({
            type: 'markIntentional',
            first: target.getAttribute('data-first') || '',
            second: target.getAttribute('data-second') || '',
          });
        } else if (action === 'copy-export') {
          vscode.postMessage({ type: 'copyExport' });
        } else if (action === 'save-export') {
          vscode.postMessage({ type: 'saveExport' });
        }
      });
    })();
  </script>
</body>
</html>`;
}
function createNonce() {
  return (0, import_node_crypto.randomBytes)(16).toString("hex");
}
var WorkbenchSidebarProvider = class {
  constructor(handlers) {
    this.handlers = handlers;
    this.view = null;
    this.activeTab = "issues";
    this.data = {
      signals: [],
      sourcesAttached: false,
      textById: /* @__PURE__ */ new Map(),
      sectionTitleById: /* @__PURE__ */ new Map(),
      suppressedPairKeys: /* @__PURE__ */ new Set(),
      statusMessage: null
    };
  }
  resolveWebviewView(webviewView) {
    this.view = webviewView;
    webviewView.webview.options = {
      enableScripts: true
    };
    webviewView.webview.onDidReceiveMessage(async (msg) => {
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "selectTab" && typeof msg.tab === "string") {
        const next = msg.tab;
        if (next === "issues" || next === "sources" || next === "legend" || next === "export") {
          this.activeTab = next === "sources" && !this.data.sourcesAttached ? "issues" : next;
          this.render();
        }
      } else if (msg.type === "markIntentional") {
        const first = typeof msg.first === "string" ? msg.first : "";
        const second = typeof msg.second === "string" ? msg.second : "";
        if (first && second) {
          await this.handlers.onMarkIntentional(first, second);
        }
      } else if (msg.type === "copyExport") {
        const jsonText = JSON.stringify(buildLlmContextExport(this.data), null, 2);
        await this.handlers.onCopyExport(jsonText);
      } else if (msg.type === "saveExport") {
        const jsonText = JSON.stringify(buildLlmContextExport(this.data), null, 2);
        await this.handlers.onSaveExport(jsonText);
      }
    });
    this.render();
  }
  update(next) {
    this.data = {
      ...this.data,
      ...next
    };
    if (this.activeTab === "sources" && !this.data.sourcesAttached) {
      this.activeTab = "issues";
    }
    this.render();
  }
  getExportJson() {
    return JSON.stringify(buildLlmContextExport(this.data), null, 2);
  }
  render() {
    if (!this.view) return;
    this.view.webview.html = renderSidebarHtml(
      { ...this.data, activeTab: this.activeTab },
      createNonce()
    );
  }
};

// src/writing-mode.ts
var DocumentWritingSession = class {
  constructor(opts) {
    this.signals = [];
    this.sourcesAttached = false;
    this.statusMessage = null;
    this.disposed = false;
    this.languageId = opts.languageId;
    this.client = opts.client;
    this.onSnapshot = opts.onSnapshot;
    this.onError = opts.onError;
    this.mapped = mapDocumentText("", this.languageId);
    this.controller = createWritingModeController({
      timings: opts.timings,
      dispatchBatch: async ({ items, reqSeq, signal }) => {
        const res = await this.client.postBatch(items, { reqSeq, signal });
        if (!res) return null;
        this.signals = res.signals;
        if (res.sourcesAttached) this.sourcesAttached = true;
        this.statusMessage = null;
        return res.response;
      },
      onBatchResult: () => {
        this.emitSnapshot();
      },
      onError: (err) => {
        this.statusMessage = `Local analysis server unavailable (${err.message}).`;
        this.onError?.(err);
        this.emitSnapshot();
      },
      onStateChange: () => {
        this.emitSnapshot();
      }
    });
  }
  async analyzeInitial(sourceText) {
    if (this.disposed) return;
    this.mapped = mapDocumentText(sourceText, this.languageId);
    await this.controller.analyzeInitial({ blocks: this.mapped.blocks });
    this.emitSnapshot();
  }
  onTextChange(sourceText, cursorSourceOffset, kind = "typing") {
    if (this.disposed) return;
    this.mapped = mapDocumentText(sourceText, this.languageId);
    let caret = cursorSourceOffset !== null ? mapSourceOffsetToCaret(this.mapped.paragraphs, cursorSourceOffset) : null;
    let blocks = this.mapped.blocks;
    if (cursorSourceOffset !== null && caret === null) {
      for (const p of this.mapped.paragraphs) {
        if (cursorSourceOffset > p.sourceEnd) {
          const gap = sourceText.slice(p.sourceEnd, cursorSourceOffset);
          if (/^[ \t]+$/.test(gap)) {
            caret = { nodeId: p.nodeId, offset: p.text.length + 1 };
            blocks = this.mapped.blocks.map(
              (b) => b.nodeId === p.nodeId ? { ...b, text: `${b.text} ` } : b
            );
            break;
          }
        }
      }
    }
    this.controller.onInput({ blocks, caret, kind });
  }
  onSelectionChange(cursorSourceOffset) {
    if (this.disposed) return;
    const caret = cursorSourceOffset !== null ? mapSourceOffsetToCaret(this.mapped.paragraphs, cursorSourceOffset) : null;
    this.controller.onCursorMove({ blocks: this.mapped.blocks, caret });
  }
  async onSave(sourceText) {
    if (this.disposed) return;
    if (typeof sourceText === "string") {
      this.mapped = mapDocumentText(sourceText, this.languageId);
    }
    await this.controller.onSave({ blocks: this.mapped.blocks });
  }
  async onBlur(sourceText) {
    if (this.disposed) return;
    if (typeof sourceText === "string") {
      this.mapped = mapDocumentText(sourceText, this.languageId);
    }
    await this.controller.onBlur({ blocks: this.mapped.blocks });
  }
  setSourcesAttached(attached) {
    if (this.sourcesAttached === attached) return;
    this.sourcesAttached = attached;
    this.emitSnapshot();
  }
  getSnapshot() {
    const sentenceStatesByNode = /* @__PURE__ */ new Map();
    for (const p of this.mapped.paragraphs) {
      sentenceStatesByNode.set(p.nodeId, this.controller.getSentenceStates(p.nodeId));
    }
    return {
      mapped: this.mapped,
      signals: this.signals,
      sourcesAttached: this.sourcesAttached,
      activeParagraphId: this.controller.getActiveParagraphId(),
      sentenceStatesByNode,
      statusMessage: this.statusMessage
    };
  }
  getReqSeq() {
    return this.controller.getReqSeq();
  }
  dispose() {
    this.disposed = true;
    this.controller.dispose();
  }
  emitSnapshot() {
    if (this.disposed) return;
    this.onSnapshot?.(this.getSnapshot());
  }
};

// src/extension.ts
function isSupportedLanguage(langId) {
  return langId === "latex" || langId === "markdown";
}
function readConfig() {
  const cfg = vscode3.workspace.getConfiguration("semanticTextWorkbench");
  const rawUrl = cfg.get("backendUrl", DEFAULT_BACKEND_URL);
  const overlaysEnabled = cfg.get("overlaysEnabled", true);
  const proposalsEnabled = cfg.get("proposalsEnabled", false);
  try {
    return {
      backendUrl: assertLoopbackUrl(rawUrl),
      overlaysEnabled,
      proposalsEnabled,
      invalidUrlWarning: null
    };
  } catch (err) {
    return {
      backendUrl: DEFAULT_BACKEND_URL,
      overlaysEnabled,
      proposalsEnabled,
      invalidUrlWarning: err instanceof Error ? err.message : String(err)
    };
  }
}
function activate(context) {
  const initialCfg = readConfig();
  if (initialCfg.invalidUrlWarning) {
    void vscode3.window.showWarningMessage(
      `Semantic Text Workbench: ${initialCfg.invalidUrlWarning} Falling back to ${DEFAULT_BACKEND_URL}.`
    );
  }
  let overlaysEnabled = initialCfg.overlaysEnabled;
  let proposalsEnabled = initialCfg.proposalsEnabled;
  const client = new LoopbackAnalysisClient(initialCfg.backendUrl);
  const decorations = new WorkbenchDecorationManager();
  const suppressions = new SuppressionStore(context.workspaceState);
  const diffProvider = new ProposalDiffContentProvider();
  const sessions = /* @__PURE__ */ new Map();
  const applyForEditor = (editor) => {
    if (!editor || !isSupportedLanguage(editor.document.languageId)) return;
    const session = sessions.get(editor.document.uri.toString());
    if (!session) return;
    const snapshot = session.getSnapshot();
    const plan = computeDecorationPlan(snapshot, {
      overlaysEnabled,
      suppressedPairKeys: suppressions.getAll()
    });
    decorations.apply(editor, plan);
    sidebarProvider.update({
      signals: snapshot.signals,
      sourcesAttached: snapshot.sourcesAttached,
      textById: snapshot.mapped.textById,
      sectionTitleById: snapshot.mapped.sectionTitleById,
      suppressedPairKeys: suppressions.getAll(),
      statusMessage: snapshot.statusMessage,
      documentLabel: editor.document.fileName || editor.document.uri.toString()
    });
  };
  const sidebarProvider = new WorkbenchSidebarProvider({
    onMarkIntentional: async (first, second) => {
      await suppressions.markIntentional(first, second);
      applyForEditor(vscode3.window.activeTextEditor);
    },
    onCopyExport: async (jsonText) => {
      await vscode3.env.clipboard.writeText(jsonText);
      void vscode3.window.showInformationMessage("Copied stw.signal/v2 LLM context JSON to clipboard.");
    },
    onSaveExport: async (jsonText) => {
      const target = await vscode3.window.showSaveDialog({
        filters: { JSON: ["json"] },
        saveLabel: "Save LLM Context JSON"
      });
      if (!target) return;
      await vscode3.workspace.fs.writeFile(target, Buffer.from(jsonText, "utf8"));
      void vscode3.window.showInformationMessage(`Saved LLM context JSON to ${target.fsPath}.`);
    }
  });
  const getOrCreateSession = (doc) => {
    if (!isSupportedLanguage(doc.languageId)) return null;
    const key = doc.uri.toString();
    const existing = sessions.get(key);
    if (existing) return existing;
    const session = new DocumentWritingSession({
      languageId: doc.languageId,
      client,
      onSnapshot: () => {
        const active2 = vscode3.window.activeTextEditor;
        if (active2 && active2.document.uri.toString() === key) {
          applyForEditor(active2);
        }
      }
    });
    sessions.set(key, session);
    return session;
  };
  context.subscriptions.push(
    decorations,
    diffProvider,
    vscode3.workspace.registerTextDocumentContentProvider(PROPOSAL_PREVIEW_SCHEME, diffProvider),
    vscode3.window.registerWebviewViewProvider(SIDEBAR_VIEW_ID, sidebarProvider),
    {
      dispose: () => {
        for (const s of sessions.values()) s.dispose();
        sessions.clear();
      }
    }
  );
  context.subscriptions.push(
    vscode3.workspace.onDidChangeTextDocument((event) => {
      if (!isSupportedLanguage(event.document.languageId)) return;
      const session = getOrCreateSession(event.document);
      if (!session) return;
      const active2 = vscode3.window.activeTextEditor;
      const cursorOffset = active2 && active2.document.uri.toString() === event.document.uri.toString() ? event.document.offsetAt(active2.selection.active) : null;
      let kind = "typing";
      if (event.reason === vscode3.TextDocumentChangeReason.Undo || event.reason === vscode3.TextDocumentChangeReason.Redo) {
        kind = "undo";
      } else if (event.contentChanges.some((c) => c.text.length > 20 || c.text.includes("\n\n"))) {
        kind = "paste";
      }
      session.onTextChange(event.document.getText(), cursorOffset, kind);
    })
  );
  context.subscriptions.push(
    vscode3.window.onDidChangeTextEditorSelection((event) => {
      const doc = event.textEditor.document;
      if (!isSupportedLanguage(doc.languageId)) return;
      const session = getOrCreateSession(doc);
      if (!session) return;
      const offset = doc.offsetAt(event.selections[0]?.active ?? event.textEditor.selection.active);
      session.onSelectionChange(offset);
    })
  );
  context.subscriptions.push(
    vscode3.workspace.onDidSaveTextDocument((doc) => {
      if (!isSupportedLanguage(doc.languageId)) return;
      const session = getOrCreateSession(doc);
      if (!session) return;
      void session.onSave(doc.getText());
    })
  );
  context.subscriptions.push(
    vscode3.window.onDidChangeActiveTextEditor((editor) => {
      if (!editor || !isSupportedLanguage(editor.document.languageId)) return;
      const key = editor.document.uri.toString();
      const existed = sessions.has(key);
      const session = getOrCreateSession(editor.document);
      if (!session) return;
      if (!existed) {
        void session.analyzeInitial(editor.document.getText());
      } else {
        applyForEditor(editor);
      }
    })
  );
  context.subscriptions.push(
    vscode3.workspace.onDidCloseTextDocument((doc) => {
      const key = doc.uri.toString();
      const session = sessions.get(key);
      if (session) {
        session.dispose();
        sessions.delete(key);
      }
    })
  );
  context.subscriptions.push(
    vscode3.workspace.onDidChangeConfiguration((event) => {
      if (!event.affectsConfiguration("semanticTextWorkbench")) return;
      const next = readConfig();
      if (next.invalidUrlWarning) {
        void vscode3.window.showWarningMessage(`Semantic Text Workbench: ${next.invalidUrlWarning}`);
      } else {
        client.setBackendUrl(next.backendUrl);
      }
      overlaysEnabled = next.overlaysEnabled;
      proposalsEnabled = next.proposalsEnabled;
      applyForEditor(vscode3.window.activeTextEditor);
    })
  );
  context.subscriptions.push(
    vscode3.commands.registerCommand("semanticTextWorkbench.toggleOverlays", async () => {
      overlaysEnabled = !overlaysEnabled;
      const cfg = vscode3.workspace.getConfiguration("semanticTextWorkbench");
      await cfg.update("overlaysEnabled", overlaysEnabled, vscode3.ConfigurationTarget.Global);
      const active2 = vscode3.window.activeTextEditor;
      if (active2) {
        if (overlaysEnabled) {
          applyForEditor(active2);
        } else {
          decorations.clear(active2);
        }
      }
      void vscode3.window.showInformationMessage(
        overlaysEnabled ? "Semantic Text Workbench overlays enabled." : "Semantic Text Workbench overlays paused (clean mode)."
      );
    }),
    vscode3.commands.registerCommand("semanticTextWorkbench.analyzeNow", async () => {
      const active2 = vscode3.window.activeTextEditor;
      if (!active2 || !isSupportedLanguage(active2.document.languageId)) {
        void vscode3.window.showInformationMessage(
          "Open a LaTeX (.tex) or Markdown (.md) document to run Semantic Text Workbench analysis."
        );
        return;
      }
      const session = getOrCreateSession(active2.document);
      if (!session) return;
      await session.onSave(active2.document.getText());
      applyForEditor(active2);
    }),
    vscode3.commands.registerCommand("semanticTextWorkbench.openSidebar", async () => {
      await vscode3.commands.executeCommand("workbench.view.extension.semanticTextWorkbench");
    }),
    vscode3.commands.registerCommand("semanticTextWorkbench.exportContext", async () => {
      const jsonText = sidebarProvider.getExportJson();
      await vscode3.env.clipboard.writeText(jsonText);
      void vscode3.window.showInformationMessage("Copied stw.signal/v2 LLM context JSON to clipboard.");
    }),
    vscode3.commands.registerCommand("semanticTextWorkbench.proposeRewrite", async () => {
      await runProposeRewriteCommand({
        editor: vscode3.window.activeTextEditor,
        proposalsEnabled,
        client,
        diffProvider
      });
    })
  );
  const active = vscode3.window.activeTextEditor;
  if (active && isSupportedLanguage(active.document.languageId)) {
    const session = getOrCreateSession(active.document);
    if (session) {
      void session.analyzeInitial(active.document.getText());
    }
  }
}
function deactivate() {
}
// Annotate the CommonJS export names for ESM import in node:
0 && (module.exports = {
  activate,
  deactivate
});
