/** Milliseconds in the original video, followed by normalised xyxy coordinates. */
export type BoxSample = [number, number, number, number, number];
export type VideoBox = [number, number, number, number];

export function prepareBoxSamples(samples: BoxSample[]): BoxSample[] {
  return samples
    .filter(
      (s) =>
        s.length === 5 &&
        s.every(Number.isFinite) &&
        s[0] >= 0 &&
        s[1] >= 0 &&
        s[2] >= 0 &&
        s[3] <= 1 &&
        s[4] <= 1 &&
        s[3] > s[1] &&
        s[4] > s[2],
    )
    .sort((a, b) => a[0] - b[0]);
}

/** Interpolate within the tracker's 3-second observation timeout, without extrapolating past the track. */
export function videoBoxAt(
  samples: BoxSample[],
  seconds: number,
): VideoBox | null {
  // The backend rounds source timestamps to milliseconds (e.g. 1/30 s → 33 ms).
  const ms = Math.round(seconds * 1000);
  if (
    !samples.length ||
    ms < samples[0][0] ||
    ms > samples[samples.length - 1][0]
  )
    return null;
  let low = 0,
    high = samples.length - 1;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (samples[mid][0] <= ms) low = mid;
    else high = mid - 1;
  }
  const before = samples[low];
  if (before[0] === ms) return [before[1], before[2], before[3], before[4]];
  const after = samples[low + 1];
  if (!after || after[0] - before[0] > 3000) return null;
  const ratio = (ms - before[0]) / (after[0] - before[0]);
  return [1, 2, 3, 4].map(
    (axis) => before[axis] + (after[axis] - before[axis]) * ratio,
  ) as VideoBox;
}

/** Enlarge a box around its centre to a minimum size, moved inside the frame where it would stick out. */
export function growBox(
  box: VideoBox,
  minWidth: number,
  minHeight: number,
): VideoBox {
  const [x1, x2] = growSide(box[0], box[2], minWidth);
  const [y1, y2] = growSide(box[1], box[3], minHeight);
  return [x1, y1, x2, y2];
}
function growSide(from: number, to: number, min: number): [number, number] {
  if (to - from >= min) return [from, to];
  const start = Math.max(0, Math.min(1 - min, (from + to - min) / 2));
  return [start, start + min];
}
