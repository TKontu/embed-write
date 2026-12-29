"use strict";
var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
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
var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

// src/main.ts
var main_exports = {};
__export(main_exports, {
  default: () => SemanticTextWorkbenchPlugin
});
module.exports = __toCommonJS(main_exports);
var import_obsidian3 = require("obsidian");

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
function createObsidianTransport(requestUrlFn) {
  return async (req) => {
    if (req.signal?.aborted) {
      const err = new Error("Request aborted");
      err.name = "AbortError";
      throw err;
    }
    const res = await requestUrlFn({
      url: req.url,
      method: req.method,
      contentType: req.method === "POST" ? "application/json" : void 0,
      headers: req.headers,
      body: req.body,
      throw: false
    });
    if (req.signal?.aborted) {
      const err = new Error("Request aborted");
      err.name = "AbortError";
      throw err;
    }
    let parsedJson = res.json;
    if (parsedJson === void 0 && typeof res.text === "string" && res.text.trim()) {
      try {
        parsedJson = JSON.parse(res.text);
      } catch {
        parsedJson = null;
      }
    }
    return { status: res.status, json: parsedJson };
  };
}
var LoopbackAnalysisClient = class {
  constructor(backendUrl, transport) {
    this.latestReqSeq = 0;
    this.backendUrl = assertLoopbackUrl(backendUrl);
    this.transport = transport;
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
    if (Array.isArray(payload)) {
      return { results: payload };
    }
    if (payload && typeof payload === "object") {
      const rec = payload;
      return {
        results: Array.isArray(rec.results) ? rec.results : [],
        sources_attached: rec.sources_attached === true ? true : void 0
      };
    }
    return { results: [] };
  }
};

// src/cm6-extension.ts
var import_state = require("@codemirror/state");
var import_view = require("@codemirror/view");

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

// src/cm6-extension.ts
var FENCE_OPEN_RE = /^\s{0,3}(`{3,}|~{3,})/;
var HEADING_RE = /^\s{0,3}(#{1,6})\s+(.*)$/;
var HR_RE = /^\s{0,3}(?:[-*_]\s*){3,}$/;
var TABLE_SEP_RE = /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/;
var TABLE_PIPE_ROW_RE = /^\s*\|.*\|\s*$/;
function slugifyHeading(heading, index) {
  const slug = heading.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  return slug ? `sec-${slug}` : `sec-${index}`;
}
function parseMarkdownParagraphs(doc, caretPos = null) {
  const totalLines = doc.lines;
  let lineNo = 1;
  if (totalLines >= 1 && /^---\s*$/.test(doc.line(1).text)) {
    let closedAt = -1;
    for (let i = 2; i <= totalLines; i += 1) {
      const t = doc.line(i).text;
      if (/^(?:---|\.\.\.)\s*$/.test(t)) {
        closedAt = i;
        break;
      }
    }
    if (closedAt > 0) {
      lineNo = closedAt + 1;
    }
  }
  let sectionId = "doc";
  let sectionHeading = "";
  let sectionCounter = 0;
  let paraCounter = 0;
  const paragraphs = [];
  let inFence = false;
  let fenceChar = "";
  let fenceLen = 0;
  let inMath = false;
  let bufFrom = -1;
  let bufTo = -1;
  const flushParagraph = () => {
    if (bufFrom < 0 || bufTo <= bufFrom) {
      bufFrom = -1;
      bufTo = -1;
      return;
    }
    const text = doc.sliceString(bufFrom, bufTo);
    if (!text.trim()) {
      bufFrom = -1;
      bufTo = -1;
      return;
    }
    paraCounter += 1;
    const nodeId = `p${paraCounter}`;
    const isCaretPara = caretPos !== null && caretPos >= bufFrom && caretPos <= bufTo;
    const split = splitCompletedSentences(text, { requireTrailingSpace: isCaretPara });
    const sentences = [];
    let sIdx = 0;
    for (const s of split.completed) {
      sentences.push({
        index: sIdx,
        from: bufFrom + s.start,
        to: bufFrom + s.end,
        localStart: s.start,
        localEnd: s.end,
        text: s.text,
        completed: true
      });
      sIdx += 1;
    }
    if (split.incomplete) {
      sentences.push({
        index: sIdx,
        from: bufFrom + split.incomplete.start,
        to: bufFrom + split.incomplete.end,
        localStart: split.incomplete.start,
        localEnd: split.incomplete.end,
        text: split.incomplete.text,
        completed: false
      });
    }
    paragraphs.push({
      nodeId,
      from: bufFrom,
      to: bufTo,
      text,
      sectionId,
      sectionHeading,
      sentences
    });
    bufFrom = -1;
    bufTo = -1;
  };
  while (lineNo <= totalLines) {
    const line = doc.line(lineNo);
    const text = line.text;
    const trimmed = text.trim();
    if (inFence) {
      const closeRe = new RegExp(`^\\s{0,3}${fenceChar}{${fenceLen},}\\s*$`);
      if (closeRe.test(text)) {
        inFence = false;
        fenceChar = "";
        fenceLen = 0;
      }
      lineNo += 1;
      continue;
    }
    const fenceMatch = FENCE_OPEN_RE.exec(text);
    if (fenceMatch) {
      flushParagraph();
      inFence = true;
      fenceChar = fenceMatch[1][0];
      fenceLen = fenceMatch[1].length;
      lineNo += 1;
      continue;
    }
    if (inMath) {
      if (trimmed.endsWith("$$")) {
        inMath = false;
      }
      lineNo += 1;
      continue;
    }
    if (trimmed.startsWith("$$")) {
      flushParagraph();
      if (trimmed.length === 2 || !trimmed.endsWith("$$")) {
        inMath = true;
      }
      lineNo += 1;
      continue;
    }
    if (!trimmed || HR_RE.test(text)) {
      flushParagraph();
      lineNo += 1;
      continue;
    }
    const headingMatch = HEADING_RE.exec(text);
    if (headingMatch) {
      flushParagraph();
      sectionCounter += 1;
      sectionHeading = headingMatch[2].trim();
      sectionId = slugifyHeading(sectionHeading, sectionCounter);
      lineNo += 1;
      continue;
    }
    const nextLineText = lineNo < totalLines ? doc.line(lineNo + 1).text : "";
    const isTableStart = TABLE_PIPE_ROW_RE.test(text) || TABLE_SEP_RE.test(text) || text.includes("|") && TABLE_SEP_RE.test(nextLineText);
    if (isTableStart) {
      flushParagraph();
      lineNo += 1;
      while (lineNo <= totalLines) {
        const t = doc.line(lineNo).text;
        if (!t.trim() || !t.includes("|") && !TABLE_SEP_RE.test(t)) break;
        lineNo += 1;
      }
      continue;
    }
    if (bufFrom < 0) {
      bufFrom = line.from;
    }
    bufTo = line.to;
    lineNo += 1;
  }
  flushParagraph();
  return paragraphs;
}
function computeSentenceFieldState(state) {
  const caretPos = state.selection.main.head;
  const paragraphs = parseMarkdownParagraphs(state.doc, caretPos);
  let activeParagraphId = null;
  let activeSentenceKey = null;
  for (const para of paragraphs) {
    if (caretPos >= para.from && caretPos <= para.to) {
      activeParagraphId = para.nodeId;
      for (const s of para.sentences) {
        if (caretPos >= s.from && caretPos <= s.to) {
          activeSentenceKey = `${para.nodeId}:${s.index}`;
          break;
        }
      }
      if (!activeSentenceKey && para.sentences.length > 0) {
        const last = para.sentences[para.sentences.length - 1];
        activeSentenceKey = `${para.nodeId}:${last.index}`;
      }
      break;
    }
  }
  return { paragraphs, activeParagraphId, activeSentenceKey };
}
var sentenceStateField = import_state.StateField.define({
  create(state) {
    return computeSentenceFieldState(state);
  },
  update(value, tr) {
    if (!tr.docChanged && !tr.selection) {
      return value;
    }
    return computeSentenceFieldState(tr.state);
  }
});
var setAnalysisResultsEffect = import_state.StateEffect.define();
var setOverlayConfigEffect = import_state.StateEffect.define();
var markIntentionalEffect = import_state.StateEffect.define();
var setOpenPopoverEffect = import_state.StateEffect.define();
var analysisStateField = import_state.StateField.define({
  create() {
    return {
      signals: [],
      sourcesAttached: false,
      suppressedPairKeys: /* @__PURE__ */ new Set(),
      overlaysEnabled: true,
      showRoleTints: true,
      showMarginNotes: true,
      scoredSentenceTexts: /* @__PURE__ */ new Map(),
      roleByNodeId: /* @__PURE__ */ new Map(),
      openPopoverNodeId: null
    };
  },
  update(value, tr) {
    let next = value;
    for (const effect of tr.effects) {
      if (effect.is(setAnalysisResultsEffect)) {
        const { signals, sourcesAttached, scoredBlocks } = effect.value;
        const scoredMap = new Map(next.scoredSentenceTexts);
        for (const b of scoredBlocks) {
          const split = splitCompletedSentences(b.text);
          const set = new Set(split.completed.map((s) => s.text));
          if (split.incomplete?.text) set.add(split.incomplete.text);
          scoredMap.set(b.nodeId, set);
        }
        const roleMap = /* @__PURE__ */ new Map();
        const nodeIds = new Set(signals.map((s) => s.node_id));
        for (const nodeId of nodeIds) {
          const role = extractParagraphRole(nodeId, signals);
          if (role) roleMap.set(nodeId, role);
        }
        next = {
          ...next,
          signals,
          sourcesAttached,
          scoredSentenceTexts: scoredMap,
          roleByNodeId: roleMap
        };
      } else if (effect.is(setOverlayConfigEffect)) {
        next = {
          ...next,
          ...effect.value
        };
      } else if (effect.is(markIntentionalEffect)) {
        const key = makePairKey(effect.value.first, effect.value.second);
        const updated = new Set(next.suppressedPairKeys);
        if (key) updated.add(key);
        next = {
          ...next,
          suppressedPairKeys: updated,
          openPopoverNodeId: null
        };
      } else if (effect.is(setOpenPopoverEffect)) {
        next = {
          ...next,
          openPopoverNodeId: effect.value
        };
      }
    }
    if (next.openPopoverNodeId !== null) {
      if (tr.docChanged) {
        next = { ...next, openPopoverNodeId: null };
      } else if (tr.selection) {
        const activeParagraphId = tr.state.field(sentenceStateField, false)?.activeParagraphId ?? null;
        if (activeParagraphId === next.openPopoverNodeId) {
          next = { ...next, openPopoverNodeId: null };
        }
      }
    }
    return next;
  }
});
var ParagraphNotePillWidget = class extends import_view.WidgetType {
  constructor(note, isExpanded, onToggle) {
    super();
    this.note = note;
    this.isExpanded = isExpanded;
    this.onToggle = onToggle;
  }
  eq(other) {
    return other.note.nodeId === this.note.nodeId && other.note.kind === this.note.kind && other.note.pillLabel === this.note.pillLabel && other.isExpanded === this.isExpanded;
  }
  toDOM() {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "stw-para-note-pill";
    btn.dataset.nodeId = this.note.nodeId;
    btn.dataset.noteKind = this.note.kind;
    btn.setAttribute("aria-expanded", String(this.isExpanded));
    btn.setAttribute("aria-label", `${this.note.title} (${this.note.tier})`);
    const dot = document.createElement("span");
    dot.className = "stw-pill-dot";
    dot.setAttribute("aria-hidden", "true");
    const label = document.createElement("span");
    label.className = "stw-pill-label";
    label.textContent = this.note.pillLabel;
    btn.append(dot, label);
    btn.addEventListener("mousedown", (ev) => {
      ev.preventDefault();
    });
    btn.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      this.onToggle(this.note, btn);
    });
    return btn;
  }
  ignoreEvent() {
    return true;
  }
};
function renderPeerContextPopover(popoverEl, note, opts) {
  popoverEl.className = "stw-para-note-popover";
  popoverEl.dataset.nodeId = note.nodeId;
  popoverEl.dataset.noteKind = note.kind;
  const head = document.createElement("div");
  head.className = "stw-popover-head";
  const title = document.createElement("span");
  title.className = "stw-popover-title";
  title.textContent = note.title;
  const tier = document.createElement("span");
  tier.className = "stw-popover-tier";
  tier.textContent = note.tier;
  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "stw-popover-close";
  closeBtn.textContent = "Close";
  closeBtn.addEventListener("click", () => opts.onClose());
  head.append(title, tier, closeBtn);
  const summary = document.createElement("p");
  summary.className = "stw-popover-summary";
  summary.textContent = note.summary;
  const peerGrid = document.createElement("div");
  peerGrid.className = "stw-peer-comparison";
  if (note.currentText) {
    const currentBox = document.createElement("div");
    currentBox.className = "stw-peer-card";
    const currentLabel = document.createElement("div");
    currentLabel.className = "stw-peer-label";
    currentLabel.textContent = "This passage";
    const currentBody = document.createElement("p");
    currentBody.className = "stw-peer-text";
    currentBody.textContent = note.currentText;
    currentBox.append(currentLabel, currentBody);
    peerGrid.append(currentBox);
  }
  const peerBox = document.createElement("div");
  peerBox.className = "stw-peer-card";
  const peerLabel = document.createElement("div");
  peerLabel.className = "stw-peer-label";
  peerLabel.textContent = note.peerLabel;
  const peerBody = document.createElement("p");
  peerBody.className = "stw-peer-text";
  peerBody.textContent = note.peerText;
  peerBox.append(peerLabel, peerBody);
  peerGrid.append(peerBox);
  const actions = document.createElement("div");
  actions.className = "stw-popover-actions";
  const intentionalBtn = document.createElement("button");
  intentionalBtn.type = "button";
  intentionalBtn.className = "stw-btn-intentional";
  intentionalBtn.textContent = "Mark intentional";
  intentionalBtn.addEventListener("click", () => {
    opts.onMarkIntentional(note.suppressionPair);
  });
  actions.append(intentionalBtn);
  popoverEl.replaceChildren(head, summary, peerGrid, actions);
  popoverEl.hidden = false;
}
function buildWorkbenchDecorations(state, onTogglePill) {
  const analysis = state.field(analysisStateField, false);
  const sentenceField = state.field(sentenceStateField, false);
  if (!analysis || !sentenceField || !analysis.overlaysEnabled) {
    return import_view.Decoration.none;
  }
  const textById = /* @__PURE__ */ new Map();
  for (const para of sentenceField.paragraphs) {
    textById.set(para.nodeId, para.text);
  }
  const builder = new import_state.RangeSetBuilder();
  for (const para of sentenceField.paragraphs) {
    const isCaretPara = sentenceField.activeParagraphId === para.nodeId;
    const role = analysis.showRoleTints ? analysis.roleByNodeId.get(para.nodeId) ?? null : null;
    const scoredSet = analysis.scoredSentenceTexts.get(para.nodeId) ?? null;
    if (role && scoredSet) {
      for (const s of para.sentences) {
        const sentenceKey = `${para.nodeId}:${s.index}`;
        const isActiveSentence = sentenceField.activeSentenceKey === sentenceKey;
        if (isActiveSentence) continue;
        if (!s.completed) continue;
        if (!scoredSet.has(s.text)) continue;
        if (s.from >= s.to) continue;
        builder.add(
          s.from,
          s.to,
          import_view.Decoration.mark({
            class: `stw-role-tint stw-role-${role.cssSlug}`,
            attributes: {
              "data-stw-role": role.cssSlug,
              "data-stw-node-id": para.nodeId
            }
          })
        );
      }
    }
    if (analysis.showMarginNotes && !isCaretPara && para.sentences.length > 0 && para.sentences.every((s) => s.completed)) {
      const note = selectParagraphGuidingNote(para.nodeId, analysis.signals, {
        sourcesAttached: analysis.sourcesAttached,
        suppressedPairKeys: analysis.suppressedPairKeys,
        textById
      });
      if (note) {
        const isExpanded = analysis.openPopoverNodeId === para.nodeId;
        builder.add(
          para.to,
          para.to,
          import_view.Decoration.widget({
            widget: new ParagraphNotePillWidget(note, isExpanded, onTogglePill),
            side: 1
          })
        );
      }
    }
  }
  return builder.finish();
}
function toBlocksAndCaret(state) {
  const sf = state.field(sentenceStateField);
  const caretPos = state.selection.main.head;
  const blocks = [];
  const textById = /* @__PURE__ */ new Map();
  let caret = null;
  for (const para of sf.paragraphs) {
    blocks.push({
      nodeId: para.nodeId,
      text: para.text,
      sectionId: para.sectionId,
      sectionHeading: para.sectionHeading
    });
    textById.set(para.nodeId, para.text);
    if (caretPos >= para.from && caretPos <= para.to) {
      caret = {
        nodeId: para.nodeId,
        offset: Math.max(0, Math.min(para.text.length, caretPos - para.from))
      };
    }
  }
  return { blocks, caret, textById };
}
function createWorkbenchCM6Extension(options) {
  const controllersByView = /* @__PURE__ */ new WeakMap();
  const plugin = import_view.ViewPlugin.fromClass(
    class BatchSyncPlugin {
      constructor(view) {
        this.view = view;
        this.latestSourcesAttached = false;
        this.openPopoverNodeId = null;
        this.handleTogglePill = (note, anchor) => {
          if (!this.popoverEl) return;
          const current = this.view.state.field(analysisStateField).openPopoverNodeId;
          if (current === note.nodeId && !this.popoverEl.hidden) {
            this.closePopover();
            return;
          }
          this.openPopoverNodeId = note.nodeId;
          this.view.dispatch({ effects: setOpenPopoverEffect.of(note.nodeId) });
          renderPeerContextPopover(this.popoverEl, note, {
            onMarkIntentional: (pair) => {
              this.hidePopoverDom();
              this.view.dispatch({ effects: markIntentionalEffect.of(pair) });
            },
            onClose: () => this.closePopover()
          });
          try {
            const hostRect = this.view.dom.getBoundingClientRect();
            const btnRect = anchor.getBoundingClientRect();
            const top = Math.max(8, Math.round(btnRect.bottom - hostRect.top + 6));
            this.popoverEl.style.top = `${top}px`;
          } catch {
          }
        };
        this.popoverEl = typeof document !== "undefined" ? document.createElement("div") : null;
        if (this.popoverEl) {
          this.popoverEl.className = "stw-para-note-popover";
          this.popoverEl.hidden = true;
          this.view.dom.appendChild(this.popoverEl);
        }
        if (options.getInitialConfig) {
          const cfg = options.getInitialConfig();
          queueMicrotask(() => {
            if (!this.view.dom.isConnected) return;
            this.view.dispatch({ effects: setOverlayConfigEffect.of(cfg) });
          });
        }
        this.controller = createWritingModeController({
          timings: options.timings,
          dispatchBatch: async ({ items, reqSeq, signal }) => {
            const client = options.getClient();
            return client.postBatch(items, { reqSeq, signal });
          },
          onBatchResult: (response) => {
            const batchRes = response;
            const signals = flattenBatchSignals(batchRes);
            if (batchRes?.sources_attached !== void 0) {
              this.latestSourcesAttached = batchRes.sources_attached === true;
            }
            const { blocks, textById } = toBlocksAndCaret(this.view.state);
            this.view.dispatch({
              effects: setAnalysisResultsEffect.of({
                signals,
                sourcesAttached: this.latestSourcesAttached,
                scoredBlocks: blocks
              })
            });
            const analysis = this.view.state.field(analysisStateField);
            options.onAnalysisUpdate?.({
              signals: analysis.signals,
              sourcesAttached: analysis.sourcesAttached,
              textById,
              suppressedPairKeys: analysis.suppressedPairKeys
            });
          },
          onError: (err) => {
            options.onError?.(err);
          }
        });
        controllersByView.set(view, this.controller);
        this.onBlurListener = () => {
          const { blocks } = toBlocksAndCaret(this.view.state);
          void this.controller.onBlur({ blocks });
        };
        this.view.contentDOM.addEventListener("blur", this.onBlurListener);
        this.decorations = buildWorkbenchDecorations(view.state, this.handleTogglePill);
        if (options.analyzeOnInit !== false) {
          const { blocks } = toBlocksAndCaret(view.state);
          if (blocks.length > 0) {
            void this.controller.analyzeInitial({ blocks });
          }
        }
      }
      hidePopoverDom() {
        if (this.popoverEl) {
          this.popoverEl.hidden = true;
          this.popoverEl.replaceChildren();
        }
        this.openPopoverNodeId = null;
      }
      closePopover() {
        this.hidePopoverDom();
        const current = this.view.state.field(analysisStateField, false)?.openPopoverNodeId ?? null;
        if (current !== null) {
          this.view.dispatch({ effects: setOpenPopoverEffect.of(null) });
        }
      }
      update(update) {
        const hasMarkIntentional = update.transactions.some(
          (tr) => tr.effects.some((e) => e.is(markIntentionalEffect))
        );
        const effectsChanged = hasMarkIntentional || update.transactions.some(
          (tr) => tr.effects.some(
            (e) => e.is(setAnalysisResultsEffect) || e.is(setOverlayConfigEffect) || e.is(setOpenPopoverEffect)
          )
        );
        if (this.popoverEl && !this.popoverEl.hidden && this.openPopoverNodeId !== null) {
          const activeParagraphId = update.state.field(sentenceStateField, false)?.activeParagraphId ?? null;
          const fieldOpenPopover = update.state.field(analysisStateField, false)?.openPopoverNodeId ?? null;
          if (update.docChanged || activeParagraphId === this.openPopoverNodeId || fieldOpenPopover === null) {
            this.hidePopoverDom();
          }
        }
        if (hasMarkIntentional) {
          const analysis = update.state.field(analysisStateField);
          const { textById } = toBlocksAndCaret(update.state);
          options.onAnalysisUpdate?.({
            signals: analysis.signals,
            sourcesAttached: analysis.sourcesAttached,
            textById,
            suppressedPairKeys: analysis.suppressedPairKeys
          });
        }
        if (update.docChanged) {
          const { blocks, caret } = toBlocksAndCaret(update.state);
          const isPaste = update.transactions.some((tr) => tr.isUserEvent("input.paste"));
          const isUndo = update.transactions.some(
            (tr) => tr.isUserEvent("undo") || tr.isUserEvent("redo")
          );
          const kind = isPaste ? "paste" : isUndo ? "undo" : "typing";
          this.controller.onInput({ blocks, caret, kind });
        } else if (update.selectionSet) {
          const { blocks, caret } = toBlocksAndCaret(update.state);
          this.controller.onCursorMove({ blocks, caret });
        }
        if (update.docChanged || update.selectionSet || effectsChanged) {
          this.decorations = buildWorkbenchDecorations(update.state, this.handleTogglePill);
        }
      }
      destroy() {
        this.view.contentDOM.removeEventListener("blur", this.onBlurListener);
        this.controller.dispose();
        controllersByView.delete(this.view);
        if (this.popoverEl && this.popoverEl.parentNode) {
          this.popoverEl.parentNode.removeChild(this.popoverEl);
        }
      }
    },
    {
      decorations: (v) => v.decorations
    }
  );
  const handle = {
    async forceAnalyze(view) {
      const controller = controllersByView.get(view);
      if (!controller) return;
      const { blocks } = toBlocksAndCaret(view.state);
      await controller.onSave({ blocks });
    },
    markIntentional(view, pair) {
      view.dispatch({ effects: markIntentionalEffect.of(pair) });
    },
    setConfig(view, cfg) {
      view.dispatch({ effects: setOverlayConfigEffect.of(cfg) });
    }
  };
  return {
    extension: [sentenceStateField, analysisStateField, plugin],
    handle
  };
}

// src/settings.ts
var import_obsidian = require("obsidian");
var DEFAULT_SETTINGS = Object.freeze({
  backendUrl: DEFAULT_BACKEND_URL,
  overlaysEnabled: true,
  showRoleTints: true,
  showMarginNotes: true
});
function validateBackendUrl(rawUrl) {
  try {
    const normalized = assertLoopbackUrl(rawUrl);
    return { ok: true, normalized };
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : "Only local loopback URLs are permitted (I9)."
    };
  }
}
var WorkbenchSettingTab = class extends import_obsidian.PluginSettingTab {
  constructor(app, plugin) {
    super(app, plugin);
    this.plugin = plugin;
  }
  display() {
    const { containerEl } = this;
    containerEl.empty();
    containerEl.addClass("stw-settings");
    containerEl.createEl("h2", { text: "Semantic Text Workbench" });
    containerEl.createEl("p", {
      cls: "stw-settings-subtitle",
      text: "Calm, completed-sentence-only writing overlays powered strictly by your local loopback analysis server."
    });
    const errorEl = containerEl.createDiv({ cls: "stw-settings-error" });
    errorEl.hidden = true;
    new import_obsidian.Setting(containerEl).setName("Local analysis server URL").setDesc("Loopback only: http://127.0.0.1:<port>, http://localhost:<port>, or http://[::1]:<port>.").addText(
      (text) => text.setPlaceholder(DEFAULT_BACKEND_URL).setValue(this.plugin.settings.backendUrl).onChange(async (value) => {
        const check = validateBackendUrl(value);
        if (!check.ok) {
          errorEl.textContent = check.error;
          errorEl.hidden = false;
          return;
        }
        errorEl.textContent = "";
        errorEl.hidden = true;
        this.plugin.settings.backendUrl = check.normalized;
        await this.plugin.saveSettings();
        this.plugin.applySettingsChange();
      })
    );
    new import_obsidian.Setting(containerEl).setName("Enable calm overlays").setDesc("Show subtle role tints on completed sentences and quiet paragraph margin notes.").addToggle(
      (toggle) => toggle.setValue(this.plugin.settings.overlaysEnabled).onChange(async (value) => {
        this.plugin.settings.overlaysEnabled = value;
        await this.plugin.saveSettings();
        this.plugin.applySettingsChange();
      })
    );
    new import_obsidian.Setting(containerEl).setName("Sentence role tints").setDesc("Apply gentle background tints to completed, scored sentences without layout reflow.").addToggle(
      (toggle) => toggle.setValue(this.plugin.settings.showRoleTints).onChange(async (value) => {
        this.plugin.settings.showRoleTints = value;
        await this.plugin.saveSettings();
        this.plugin.applySettingsChange();
      })
    );
    new import_obsidian.Setting(containerEl).setName("Paragraph margin notes").setDesc("Show at most one quiet note pill per completed paragraph when the caret is elsewhere.").addToggle(
      (toggle) => toggle.setValue(this.plugin.settings.showMarginNotes).onChange(async (value) => {
        this.plugin.settings.showMarginNotes = value;
        await this.plugin.saveSettings();
        this.plugin.applySettingsChange();
      })
    );
  }
};

// src/side-view.ts
var import_obsidian2 = require("obsidian");
var WORKBENCH_VIEW_TYPE = "semantic-text-workbench-side-view";
var WorkbenchSidePanelRenderer = class {
  constructor(containerEl, opts = {}) {
    this.containerEl = containerEl;
    this.opts = opts;
    this.activeTab = "issues";
    this.data = {
      signals: [],
      sourcesAttached: false,
      textById: /* @__PURE__ */ new Map(),
      suppressedPairKeys: /* @__PURE__ */ new Set(),
      statusMessage: null
    };
    this.containerEl.classList.add("stw-side-view");
    this.render();
  }
  getActiveTab() {
    return this.activeTab;
  }
  setActiveTab(tab) {
    if (tab === "sources" && !this.data.sourcesAttached) {
      this.activeTab = "issues";
    } else {
      this.activeTab = tab;
    }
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
  render() {
    const root = this.containerEl;
    root.replaceChildren();
    const header = document.createElement("div");
    header.className = "stw-side-header";
    const heading = document.createElement("h3");
    heading.className = "stw-side-title";
    heading.textContent = "Workbench";
    header.append(heading);
    if (this.data.statusMessage) {
      const status = document.createElement("div");
      status.className = "stw-side-status";
      status.textContent = this.data.statusMessage;
      header.append(status);
    }
    const tabs = document.createElement("div");
    tabs.className = "stw-side-tabs";
    tabs.setAttribute("role", "tablist");
    const issues = extractAllIssues(this.data.signals, {
      sourcesAttached: this.data.sourcesAttached,
      suppressedPairKeys: this.data.suppressedPairKeys,
      textById: this.data.textById
    });
    const sources = extractSourceItems(this.data.signals, this.data.sourcesAttached);
    const tabDefs = [
      { id: "issues", label: issues.length > 0 ? `Issues (${issues.length})` : "Issues" },
      {
        id: "sources",
        label: sources.length > 0 ? `Sources (${sources.length})` : "Sources",
        hidden: !this.data.sourcesAttached
      },
      { id: "legend", label: "Legend" }
    ];
    for (const def of tabDefs) {
      if (def.hidden) continue;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "stw-side-tab";
      btn.dataset.tab = def.id;
      btn.setAttribute("role", "tab");
      const isSelected = this.activeTab === def.id;
      btn.setAttribute("aria-selected", String(isSelected));
      if (isSelected) btn.classList.add("is-active");
      btn.textContent = def.label;
      btn.addEventListener("click", () => this.setActiveTab(def.id));
      tabs.append(btn);
    }
    const body = document.createElement("div");
    body.className = "stw-side-body";
    body.setAttribute("role", "tabpanel");
    if (this.activeTab === "issues") {
      this.renderIssues(body, issues);
    } else if (this.activeTab === "sources" && this.data.sourcesAttached) {
      this.renderSources(body, sources);
    } else {
      this.renderLegend(body);
    }
    root.append(header, tabs, body);
  }
  renderIssues(container, issues) {
    if (issues.length === 0) {
      const empty = document.createElement("p");
      empty.className = "stw-empty-state";
      empty.textContent = "No notes for completed paragraphs in this document.";
      container.append(empty);
      return;
    }
    const list = document.createElement("div");
    list.className = "stw-issue-list";
    for (const item of issues) {
      const card = document.createElement("article");
      card.className = "stw-issue-card";
      card.dataset.nodeId = item.nodeId;
      card.dataset.noteKind = item.kind;
      const cardHead = document.createElement("div");
      cardHead.className = "stw-issue-head";
      const title = document.createElement("span");
      title.className = "stw-issue-title";
      title.textContent = item.title;
      const tier = document.createElement("span");
      tier.className = "stw-issue-tier";
      tier.textContent = item.tier;
      cardHead.append(title, tier);
      const summary = document.createElement("p");
      summary.className = "stw-issue-summary";
      summary.textContent = item.summary;
      const peerGrid = document.createElement("div");
      peerGrid.className = "stw-peer-comparison";
      if (item.currentText) {
        const curBox = document.createElement("div");
        curBox.className = "stw-peer-card";
        const curLabel = document.createElement("div");
        curLabel.className = "stw-peer-label";
        curLabel.textContent = "This passage";
        const curText = document.createElement("p");
        curText.className = "stw-peer-text";
        curText.textContent = item.currentText;
        curBox.append(curLabel, curText);
        peerGrid.append(curBox);
      }
      const peerBox = document.createElement("div");
      peerBox.className = "stw-peer-card";
      const peerLabel = document.createElement("div");
      peerLabel.className = "stw-peer-label";
      peerLabel.textContent = item.peerLabel;
      const peerText = document.createElement("p");
      peerText.className = "stw-peer-text";
      peerText.textContent = item.peerText;
      peerBox.append(peerLabel, peerText);
      peerGrid.append(peerBox);
      const actions = document.createElement("div");
      actions.className = "stw-issue-actions";
      const intentionalBtn = document.createElement("button");
      intentionalBtn.type = "button";
      intentionalBtn.className = "stw-btn-intentional";
      intentionalBtn.textContent = "Mark intentional";
      intentionalBtn.addEventListener("click", () => {
        this.opts.onMarkIntentional?.(item.suppressionPair);
      });
      actions.append(intentionalBtn);
      card.append(cardHead, summary, peerGrid, actions);
      list.append(card);
    }
    container.append(list);
  }
  renderSources(container, sources) {
    if (sources.length === 0) {
      const empty = document.createElement("p");
      empty.className = "stw-empty-state";
      empty.textContent = "Attached sources are active; no source notes apply yet.";
      container.append(empty);
      return;
    }
    const list = document.createElement("div");
    list.className = "stw-source-list";
    for (const src of sources) {
      const card = document.createElement("article");
      card.className = "stw-source-card";
      card.dataset.factId = src.factId;
      const head = document.createElement("div");
      head.className = "stw-issue-head";
      const title = document.createElement("span");
      title.className = "stw-issue-title";
      title.textContent = src.factId;
      const badge = document.createElement("span");
      badge.className = "stw-issue-tier";
      badge.textContent = src.overlapLabel;
      head.append(title, badge);
      const summary = document.createElement("p");
      summary.className = "stw-issue-summary";
      summary.textContent = src.summary;
      const quote = document.createElement("p");
      quote.className = "stw-peer-text";
      quote.textContent = src.factText;
      card.append(head, summary, quote);
      list.append(card);
    }
    container.append(list);
  }
  renderLegend(container) {
    const spec = getLegendSpec();
    const rolesSection = document.createElement("section");
    rolesSection.className = "stw-legend-section";
    const rolesTitle = document.createElement("h4");
    rolesTitle.className = "stw-legend-heading";
    rolesTitle.textContent = spec.rolesTitle;
    rolesSection.append(rolesTitle);
    const confKey = document.createElement("div");
    confKey.className = "stw-legend-conf-key";
    for (const item of spec.confidenceKey) {
      const span = document.createElement("span");
      span.className = "stw-legend-conf-item";
      span.textContent = item.text;
      confKey.append(span);
    }
    rolesSection.append(confKey);
    const roleList = document.createElement("ul");
    roleList.className = "stw-legend-list";
    for (const role of spec.roles) {
      const li = document.createElement("li");
      li.className = "stw-legend-item";
      li.dataset.role = role.cssSlug;
      const swatch = document.createElement("span");
      swatch.className = `stw-legend-swatch stw-swatch-${role.cssSlug}`;
      swatch.setAttribute("aria-hidden", "true");
      const textWrap = document.createElement("div");
      textWrap.className = "stw-legend-text";
      const name = document.createElement("span");
      name.className = "stw-legend-name";
      name.textContent = role.short;
      const desc = document.createElement("span");
      desc.className = "stw-legend-desc";
      desc.textContent = role.description;
      textWrap.append(name, desc);
      li.append(swatch, textWrap);
      roleList.append(li);
    }
    rolesSection.append(roleList);
    const marksSection = document.createElement("section");
    marksSection.className = "stw-legend-section";
    const marksTitle = document.createElement("h4");
    marksTitle.className = "stw-legend-heading";
    marksTitle.textContent = spec.marksTitle;
    marksSection.append(marksTitle);
    const markList = document.createElement("ul");
    markList.className = "stw-legend-list";
    for (const mark of spec.marks) {
      const li = document.createElement("li");
      li.className = "stw-legend-item";
      const pill = document.createElement("span");
      pill.className = "stw-mark-tag";
      pill.textContent = mark.label;
      const desc = document.createElement("span");
      desc.className = "stw-legend-desc";
      desc.textContent = mark.description;
      li.append(pill, desc);
      markList.append(li);
    }
    marksSection.append(markList);
    container.append(rolesSection, marksSection);
  }
};
var WorkbenchSideView = class extends import_obsidian2.ItemView {
  constructor(leaf, opts) {
    super(leaf);
    this.renderer = null;
    this.pendingData = null;
    this.onMarkIntentional = opts.onMarkIntentional;
  }
  getViewType() {
    return WORKBENCH_VIEW_TYPE;
  }
  getDisplayText() {
    return "Semantic Text Workbench";
  }
  getIcon() {
    return "book-open";
  }
  async onOpen() {
    this.contentEl.empty();
    this.renderer = new WorkbenchSidePanelRenderer(this.contentEl, {
      onMarkIntentional: this.onMarkIntentional
    });
    if (this.pendingData) {
      this.renderer.update(this.pendingData);
    }
  }
  async onClose() {
    this.renderer = null;
    this.contentEl.empty();
  }
  updateData(next) {
    this.pendingData = { ...this.pendingData ?? {}, ...next };
    this.renderer?.update(next);
  }
};

// src/main.ts
function extractCM6View(mdView) {
  if (!mdView) return null;
  const cm = mdView.editor?.cm;
  return cm ?? null;
}
var SemanticTextWorkbenchPlugin = class extends import_obsidian3.Plugin {
  constructor() {
    super(...arguments);
    this.settings = { ...DEFAULT_SETTINGS };
    this.lastActiveMarkdownView = null;
    this.lastSideData = {
      signals: [],
      sourcesAttached: false,
      textById: /* @__PURE__ */ new Map(),
      suppressedPairKeys: /* @__PURE__ */ new Set(),
      statusMessage: null
    };
  }
  async onload() {
    await this.loadSettings();
    const transport = createObsidianTransport(import_obsidian3.requestUrl);
    this.client = new LoopbackAnalysisClient(this.settings.backendUrl, transport);
    const { extension, handle } = createWorkbenchCM6Extension({
      getClient: () => this.client,
      getInitialConfig: () => ({
        overlaysEnabled: this.settings.overlaysEnabled,
        showRoleTints: this.settings.showRoleTints,
        showMarginNotes: this.settings.showMarginNotes
      }),
      onAnalysisUpdate: (snapshot) => {
        this.lastSideData = {
          signals: snapshot.signals,
          sourcesAttached: snapshot.sourcesAttached,
          textById: snapshot.textById,
          suppressedPairKeys: snapshot.suppressedPairKeys,
          statusMessage: null
        };
        this.refreshSideViews();
      },
      onError: (err) => {
        this.lastSideData = {
          ...this.lastSideData,
          statusMessage: `Local analysis server unavailable (${err.message}).`
        };
        this.refreshSideViews();
      }
    });
    this.cm6Handle = handle;
    this.registerEditorExtension(extension);
    this.lastActiveMarkdownView = this.app.workspace.getActiveViewOfType(import_obsidian3.MarkdownView);
    this.registerEvent(
      this.app.workspace.on("active-leaf-change", (leaf) => {
        if (leaf && leaf.view instanceof import_obsidian3.MarkdownView) {
          this.lastActiveMarkdownView = leaf.view;
        }
      })
    );
    this.registerView(
      WORKBENCH_VIEW_TYPE,
      (leaf) => new WorkbenchSideView(leaf, {
        onMarkIntentional: (pair) => {
          const cm = this.getTargetCM6View();
          if (cm) {
            this.cm6Handle.markIntentional(cm, pair);
          }
        }
      })
    );
    this.addSettingTab(new WorkbenchSettingTab(this.app, this));
    this.addCommand({
      id: "toggle-overlays",
      name: "Toggle calm writing overlays",
      hotkeys: [{ modifiers: ["Mod", "Shift"], key: "O" }],
      callback: async () => {
        this.settings.overlaysEnabled = !this.settings.overlaysEnabled;
        await this.saveSettings();
        this.applySettingsChange();
        new import_obsidian3.Notice(
          this.settings.overlaysEnabled ? "Semantic Text Workbench overlays enabled." : "Semantic Text Workbench overlays paused (clean mode)."
        );
      }
    });
    this.addCommand({
      id: "open-sidebar",
      name: "Open Workbench sidebar",
      callback: () => {
        void this.activateSideView();
      }
    });
    this.addCommand({
      id: "force-analyze-note",
      name: "Analyze active note now",
      callback: async () => {
        const cm = this.getTargetCM6View();
        if (!cm) {
          new import_obsidian3.Notice("Open a Markdown note to run Semantic Text Workbench analysis.");
          return;
        }
        await this.cm6Handle.forceAnalyze(cm);
      }
    });
  }
  onunload() {
    this.lastActiveMarkdownView = null;
    this.app.workspace.detachLeavesOfType(WORKBENCH_VIEW_TYPE);
  }
  getTargetCM6View() {
    const active = this.app.workspace.getActiveViewOfType(import_obsidian3.MarkdownView);
    if (active) {
      this.lastActiveMarkdownView = active;
      const cm = extractCM6View(active);
      if (cm) return cm;
    }
    const markdownLeaves = this.app.workspace.getLeavesOfType("markdown");
    if (this.lastActiveMarkdownView) {
      const stillOpen = markdownLeaves.some((leaf) => leaf.view === this.lastActiveMarkdownView);
      if (stillOpen) {
        const cm = extractCM6View(this.lastActiveMarkdownView);
        if (cm) return cm;
      } else {
        this.lastActiveMarkdownView = null;
      }
    }
    for (const leaf of markdownLeaves) {
      if (leaf.view instanceof import_obsidian3.MarkdownView) {
        const cm = extractCM6View(leaf.view);
        if (cm) {
          this.lastActiveMarkdownView = leaf.view;
          return cm;
        }
      }
    }
    return null;
  }
  async loadSettings() {
    const raw = await this.loadData();
    const merged = {
      ...DEFAULT_SETTINGS,
      ...raw ?? {}
    };
    try {
      merged.backendUrl = assertLoopbackUrl(merged.backendUrl);
    } catch {
      merged.backendUrl = DEFAULT_BACKEND_URL;
    }
    this.settings = merged;
  }
  async saveSettings() {
    await this.saveData(this.settings);
  }
  applySettingsChange() {
    try {
      this.client.setBackendUrl(this.settings.backendUrl);
    } catch {
    }
    const cfg = {
      overlaysEnabled: this.settings.overlaysEnabled,
      showRoleTints: this.settings.showRoleTints,
      showMarginNotes: this.settings.showMarginNotes
    };
    const seen = /* @__PURE__ */ new Set();
    for (const leaf of this.app.workspace.getLeavesOfType("markdown")) {
      if (leaf.view instanceof import_obsidian3.MarkdownView) {
        const cm = extractCM6View(leaf.view);
        if (cm && !seen.has(cm)) {
          seen.add(cm);
          this.cm6Handle.setConfig(cm, cfg);
        }
      }
    }
  }
  refreshSideViews() {
    for (const leaf of this.app.workspace.getLeavesOfType(WORKBENCH_VIEW_TYPE)) {
      const view = leaf.view;
      if (view instanceof WorkbenchSideView) {
        view.updateData(this.lastSideData);
      }
    }
  }
  async activateSideView() {
    const { workspace } = this.app;
    let leaf = workspace.getLeavesOfType(WORKBENCH_VIEW_TYPE)[0];
    if (!leaf) {
      const rightLeaf = workspace.getRightLeaf(false);
      if (!rightLeaf) return;
      leaf = rightLeaf;
      await leaf.setViewState({ type: WORKBENCH_VIEW_TYPE, active: true });
    }
    workspace.revealLeaf(leaf);
    this.refreshSideViews();
  }
};
