// @ts-check
// Unwired by design: DM-03 and ED-01 consume parseMarkdown, serializeMarkdown and schema.
// openMarkdown (DM-05) is unwired by design; ED-01/ED-02 wire it.
export { parseMarkdown } from './parse.js';
export { serializeMarkdown } from './serialize.js';
export { schema } from './schema.js';
// ulid/assignIds (NI-01) unwired by design; NI-02/ED-01 wire them.
export { ulid, assignIds } from './ids.js';
export { UnsupportedNodeError } from './errors.js';
export { openMarkdown } from './open.js';
// sectionTree (HI-01) is unwired by design; HI-02/ED-01 wire it.
export { sectionTree } from './sections.js';
// blockLayer (HI-02) is unwired by design; HI-03/ED-01 wire it.
export { blockLayer } from './blocks.js';
// normalizeText/nodeHash/hashText (HS-01) are unwired by design; NI-02/HI-03/PM-02 wire them.
export { normalizeText, nodeHash, hashText } from './hash.js';
// dirtySet/dirtyRanges (HS-02) are unwired by design; HS-03/HS-04 and ED-01 wire them.
export { dirtySet, dirtyRanges } from './dirty.js';
// Sidecar helpers (NI-02) are unwired by design; NI-03/ED-01 wire them.
export {
  buildSidecar, serializeSidecar, parseSidecar, sidecarPath, bindGenre, genreBindingStatus,
} from './sidecar.js';
// createCoalescer (HS-03) is unwired by design; ED-01 wires it, HS-04 tests it.
export { createCoalescer } from './coalesce.js';
// reattachIds (NI-03) is unwired by design; ED-01 wires document open.
export { reattachIds } from './reattach.js';
// idPlugin/fixIds (NI-04) are unwired by design; ED-01 wires the plugin into the editor.
export { idPlugin, fixIds } from './idplugin.js';
// referencePlugin (DM-09): production caller is the editor's createEditor.
export { referencePlugin } from './references.js';
// admitResult/filterFresh (PM-02) are unwired by design; ED-01 and the overlay rows wire them.
export { admitResult, filterFresh } from './stale.js';
// overlayPlugin/overlayKey/overlayRanges (PM-01) are unwired by design; ED-01 wires the plugin into the editor.
export { overlayPlugin, overlayKey, overlayRanges } from './overlay.js';
// createSentenceLayer (HI-03) is unwired by design; NI-05/ED-01 wire it.
export { createSentenceLayer } from './sentences.js';
// sentenceIndex/resolveSentenceKey/parseSentenceKey (NI-05) are unwired by design; ED-01 / edit log wire it.
export { sentenceIndex, resolveSentenceKey, parseSentenceKey } from './sentencekeys.js';
// normalizeHeading/mapSectionTypes (HI-04) are unwired by design; BH-06/EX-01/ED-01 wire them.
export { normalizeHeading, mapSectionTypes } from './sectiontypes.js';
// linksPlugin/linksKey/currentLinks/resolveLinks (SL-02) are unwired by design; ED-01 wires the plugin and sidecar save/open, BH-06/generation write sources.
export { linksPlugin, linksKey, currentLinks, resolveLinks } from './links.js';
// provenancePlugin/provenanceKey/provenanceOf/currentProvenance/provenanceChanges (SL-03) are unwired by design;
// ED-01 wires the plugin and sidecar save/open, AD-06/generation insert machine nodes, EL-02/IA-05 consume changes.
export {
  provenancePlugin, provenanceKey, provenanceOf, currentProvenance, provenanceChanges,
} from './provenance.js';
// sectionSkeleton (BH-06) is unwired by design; the BH-06 editor insert-template command wires it.
export { sectionSkeleton } from './sectiontypes.js';
