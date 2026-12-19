const severity = { D00: .4, D10: .4, D20: .8, D40: 1 };

export function framePenalty(boxes) {
  const penalties = boxes.map(({ type, box: [left, top, right, bottom] }) => {
    const area = (right - left) * (bottom - top);
    // Image area is a visual cue, not a physical measurement of the defect.
    return Math.min(1, severity[type] * (.75 + .25 * Math.min(1, area / .04)));
  });
  return Math.max(0, ...penalties);
}

export function scoreCoverage(samples) {
  if (!samples.length) return null;
  const mean = samples.reduce((sum, sample) => sum + sample.penalty, 0) / samples.length;
  let worst = mean, sum = 0, left = 0;
  for (const [right, sample] of samples.entries()) {
    sum += sample.penalty;
    while (sample.time - samples[left].time >= 2) {
      sum -= samples[left++].penalty;
    }
    // A single sampled frame cannot set the worst interval.
    if (right - left >= 2 && sample.time - samples[left].time >= .5) {
      worst = Math.max(worst, sum / (right - left + 1));
    }
  }
  return Math.round(100 * (1 - (.45 * mean + .55 * worst)));
}

export function summarizeRouteScore(segments) {
  let length = 0;
  let weightedScore = 0;
  let worst = null;
  let scoredSegments = 0;
  for (const segment of segments) {
    if (segment.score === null) continue;
    const sectionLength = segment.to - segment.from;
    length += sectionLength;
    weightedScore += segment.score * sectionLength;
    scoredSegments++;
    if (worst === null || segment.score < worst.score) worst = segment;
  }
  return { score: length ? Math.round(weightedScore / length) : null, worst, scoredSegments };
}
