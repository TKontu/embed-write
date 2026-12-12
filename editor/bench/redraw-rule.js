// EP-02's frozen lines. Node identities are per-page integers, including in child-list records.
export const kindOf = {
  letter: 'letter', backspace: 'backspace', enter: 'splitJoin', join: 'splitJoin',
  one: 'signals', all: 'signals', combined: 'signals', on: 'switch', off: 'switch',
};

export const rootClass = r => r.owner === 'root' && r.type === 'attributes' && r.attribute === 'class';
const signalAttribute = name => name === 'class' || name?.startsWith('data-signal-');
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

export function judge(s) {
  const faults = [];
  const records = s.records.filter(r => !rootClass(r));
  const edited = s.before[s.index];
  const kind = kindOf[s.action];
  let expectedNodes = s.before;
  let invalid;
  if (kind === 'splitJoin') {
    const split = s.action === 'enter';
    const second = (split ? s.after : s.before)[s.index + 1];
    expectedNodes = [...s.before];
    if (split) expectedNodes.splice(s.index + 1, 0, second);
    else expectedNodes.splice(s.index + 1, 1);
    const allowed = node => node === edited || node === second;
    invalid = records.filter(r => r.owner === 'root'
      ? r.type !== 'childList' || !r.members.every(allowed) : !allowed(r.owner));
  } else if (kind === 'letter' || kind === 'backspace') {
    if (s.delta !== (kind === 'letter' ? 1 : -1)) faults.push({ textLengthChange: s.delta });
    if (!records.some(r => r.owner === edited)) faults.push('no record inside edited block');
    if (s.tinted && !s.attrsSame) faults.push('signal attributes changed');
    invalid = records.filter(r => r.owner !== edited ||
      (s.tinted && r.atBlock && r.type === 'attributes' && signalAttribute(r.attribute)));
  } else if (kind === 'signals' || kind === 'switch') {
    if (!s.valuesMatch) faults.push('display differs from requested values or blocks');
    if (s.updates !== 1) faults.push({ viewUpdates: s.updates });
    const wanted = new Set(s.expected);
    const seen = new Set();
    invalid = records.filter(r => {
      if (r.type !== 'attributes' || !r.atBlock || !signalAttribute(r.attribute) || !wanted.has(r.owner)) return true;
      seen.add(r.owner);
      return false;
    });
    const missing = s.expected.filter(id => !seen.has(id));
    if (missing.length) faults.push({ blocksWithoutAttributeRecord: missing });
  } else {
    throw new Error('unknown action ' + s.action);
  }
  if (!same(expectedNodes, s.after)) faults.push({
    expectedBlockCount: expectedNodes.length, actualBlockCount: s.after.length,
    firstDifferentIndex: expectedNodes.findIndex((id, i) => s.after[i] !== id),
  });
  if (invalid.length) faults.push({ invalidRecords: invalid.length, first: invalid[0] });
  return faults;
}

export function reading(isVoid, failedControl, mainExceptions) {
  if (isVoid) return null;
  if (Object.values(kindOf).some(kind => !(failedControl[kind] > 0))) return 'cannot tell: the check does not see a full redraw';
  if (mainExceptions) return 'Something else is redrawn';
  return 'only the blocks concerned are redrawn';
}
