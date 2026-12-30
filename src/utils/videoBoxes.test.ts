import { describe, expect, it } from "vitest";
import { growBox, prepareBoxSamples, videoBoxAt } from "./videoBoxes";
import type { BoxSample } from "./videoBoxes";

describe("video object boxes", () => {
  const samples: BoxSample[] = [
    [500, 0.1, 0.2, 0.3, 0.4],
    [1500, 0.3, 0.4, 0.7, 0.8],
    [5000, 0.2, 0.3, 0.4, 0.5],
  ];

  it("follows the selected track between detections at subsecond positions", () => {
    const box = videoBoxAt(samples, 1)!;
    [0.2, 0.3, 0.5, 0.6].forEach((coordinate, axis) =>
      expect(box[axis]).toBeCloseTo(coordinate),
    );
    expect(videoBoxAt(samples, 1.5)).toEqual([0.3, 0.4, 0.7, 0.8]);
    // Seeking backwards does not depend on the previous playback position.
    expect(videoBoxAt(samples, 0.5)).toEqual([0.1, 0.2, 0.3, 0.4]);
  });

  it("hides before appearance, after disappearance and across missing detections", () => {
    for (const seconds of [0, 0.499, 3, 5.001, 20])
      expect(videoBoxAt(samples, seconds)).toBeNull();
    expect(videoBoxAt([], 1)).toBeNull();
    expect(videoBoxAt([samples[0]], 0.5)).toEqual([0.1, 0.2, 0.3, 0.4]);
    expect(videoBoxAt([samples[0]], 0.6)).toBeNull();
  });

  it("animates sparse observations kept in one track by the 3-second tracker timeout", () => {
    const sparse: BoxSample[] = [
      [16000, 0.3, 0.56, 0.36, 0.63],
      [19000, 0.28, 0.59, 0.34, 0.67],
    ];
    const middle = videoBoxAt(sparse, 17.5)!;
    [0.29, 0.575, 0.35, 0.65].forEach((coordinate, axis) =>
      expect(middle?.[axis]).toBeCloseTo(coordinate),
    );
    expect(videoBoxAt(sparse, 19.01)).toBeNull();
  });

  it("sorts observations and rejects invalid or inverted coordinates", () => {
    expect(
      prepareBoxSamples([
        samples[1],
        [0, 0.4, 0.2, 0.1, 0.3],
        [0, 0, 0, 2, 1],
        [0, 0, NaN, 1, 1],
        samples[0],
      ]),
    ).toEqual(samples.slice(0, 2));
  });

  it("keeps the first and last decoded frame visible at fractional timestamps", () => {
    const frames: BoxSample[] = [
      [67, 0.1, 0.2, 0.3, 0.4],
      [133, 0.2, 0.3, 0.4, 0.5],
    ];
    expect(videoBoxAt(frames, 2 / 30)).toEqual(frames[0].slice(1));
    expect(videoBoxAt(frames, 4 / 30)).toEqual(frames[1].slice(1));
    expect(videoBoxAt(frames, 5 / 30)).toBeNull();
  });

  it("enlarges only small boxes for tiles, around the object and inside the frame", () => {
    const near = (box: number[], expected: number[]) =>
      expected.forEach((v, axis) => expect(box[axis]).toBeCloseTo(v));
    expect(growBox([0.2, 0.2, 0.6, 0.7], 0.1, 0.2)).toEqual([
      0.2, 0.2, 0.6, 0.7,
    ]);
    near(growBox([0.49, 0.45, 0.51, 0.55], 0.1, 0.2), [0.45, 0.4, 0.55, 0.6]);
    near(growBox([0, 0.96, 0.02, 1], 0.1, 0.2), [0, 0.8, 0.1, 1]);
  });
});
