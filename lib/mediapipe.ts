// lib/mediapipe.ts
import type {
    NormalizedLandmarkList,
    Results as FaceMeshResults,
    FaceMesh as FaceMeshClass,
} from "@mediapipe/face_mesh";
import type {Camera} from "@mediapipe/camera_utils";
import {
    drawConnectors,
    drawLandmarks,
} from "@mediapipe/drawing_utils";
import {
    FACEMESH_TESSELATION,
    FACEMESH_FACE_OVAL,
} from "@mediapipe/face_mesh";

// --------------------------------------------------
// Types
// --------------------------------------------------

export type FaceMeshDeps = {
    FaceMesh: typeof FaceMeshClass;
    FACEMESH_TESSELATION: typeof FACEMESH_TESSELATION;
    FACEMESH_FACE_OVAL: typeof FACEMESH_FACE_OVAL;
    drawConnectors: typeof drawConnectors;
    drawLandmarks: typeof drawLandmarks;
    Camera: typeof Camera;
};

let _mpPromise: Promise<FaceMeshDeps> | null = null;

// --------------------------------------------------
// Loader
// --------------------------------------------------

export function loadMediaPipe(): Promise<FaceMeshDeps> {
    if (_mpPromise) return _mpPromise;

    _mpPromise = (async () => {
        // nur dynamisch importieren (Client)
        const faceMeshMod = await import("@mediapipe/face_mesh");
        const drawing = await import("@mediapipe/drawing_utils");
        const cameraUtils = await import("@mediapipe/camera_utils");

        const {FaceMesh, FACEMESH_TESSELATION, FACEMESH_FACE_OVAL} = faceMeshMod;
        const {drawConnectors, drawLandmarks} = drawing;
        const {Camera} = cameraUtils;

        return {
            FaceMesh,
            FACEMESH_TESSELATION,
            FACEMESH_FACE_OVAL,
            drawConnectors,
            drawLandmarks,
            Camera,
        };
    })();

    return _mpPromise;
}

// --------------------------------------------------
// Config / Factory
// --------------------------------------------------

export type FaceMeshConfig = {
    selfieMode?: boolean;
    maxNumFaces?: number;
    refineLandmarks?: boolean;
    minDetectionConfidence?: number;
    minTrackingConfidence?: number;
    modelComplexity?: 0 | 1 | 2;
    onResults?: (results: FaceMeshResults) => void;
};

export async function createFaceMesh(config: FaceMeshConfig = {}) {
    const {FaceMesh, ...deps} = await loadMediaPipe();

    const faceMesh = new FaceMesh({
        locateFile: (file: string) =>
            `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`,
    });

    faceMesh.setOptions({
        selfieMode: config.selfieMode ?? true,
        maxNumFaces: config.maxNumFaces ?? 1,
        refineLandmarks: config.refineLandmarks ?? true,
        minDetectionConfidence: config.minDetectionConfidence ?? 0.5,
        minTrackingConfidence: config.minTrackingConfidence ?? 0.5,
    });

    if (config.onResults) faceMesh.onResults(config.onResults);

    return {faceMesh, ...deps};
}

// --------------------------------------------------
// Quality Heuristics
// --------------------------------------------------

export function getAverageBrightness(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number
): number {
    const {data} = ctx.getImageData(0, 0, w, h);
    let total = 0;
    const len = data.length;
    for (let i = 0; i < len; i += 4) {
        const r = data[i],
            g = data[i + 1],
            b = data[i + 2];
        // relative luminance (sRGB)
        total += 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    return total / (w * h);
}

export function estimateNoise(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number
): number {
    const {data} = ctx.getImageData(0, 0, w, h);
    let noiseSum = 0;
    let count = 0;
    for (let y = 1; y < h; y++) {
        for (let x = 1; x < w; x++) {
            const idx = (y * w + x) * 4;
            const lum =
                0.299 * data[idx] +
                0.587 * data[idx + 1] +
                0.114 * data[idx + 2];
            const idxL = (y * w + (x - 1)) * 4;
            const lumL =
                0.299 * data[idxL] +
                0.587 * data[idxL + 1] +
                0.114 * data[idxL + 2];
            noiseSum += Math.abs(lum - lumL);
            count++;
        }
    }
    return noiseSum / count;
}

export function estimateSharpness(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number
): number {
    const {data} = ctx.getImageData(0, 0, w, h);

    const gray = new Float32Array(w * h);
    for (let i = 0, j = 0; i < data.length; i += 4, j++) {
        gray[j] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    }

    const kernel = [0, -1, 0, -1, 4, -1, 0, -1, 0];
    const response: number[] = [];

    for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
            let acc = 0;
            let k = 0;
            for (let ky = -1; ky <= 1; ky++) {
                for (let kx = -1; kx <= 1; kx++) {
                    acc += gray[(y + ky) * w + (x + kx)] * kernel[k++];
                }
            }
            response.push(acc);
        }
    }

    const mean = response.reduce((a, b) => a + b, 0) / response.length;
    return (
        response.reduce((a, b) => a + (b - mean) ** 2, 0) / response.length
    );
}

// --------------------------------------------------
// Face heuristics
// --------------------------------------------------

export function isGoodFacePosition(
    landmarks: NormalizedLandmarkList
): boolean {
    const leftEye = landmarks[33];
    const rightEye = landmarks[263];
    const nose = landmarks[1];

    if (!leftEye || !rightEye || !nose) return false;

    const eyeDist = Math.abs(rightEye.x - leftEye.x);
    const centerX = nose.x;
    const centerY = nose.y;

    const centered =
        centerX > 0.35 &&
        centerX < 0.65 &&
        centerY > 0.35 &&
        centerY < 0.65;

    const closeEnough = eyeDist > 0.15;

    return centered && closeEnough;
}
