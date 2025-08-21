import React, {useCallback, useEffect, useRef, useState} from "react";
import {
    createFaceMesh,
    estimateNoise,
    estimateSharpness,
    getAverageBrightness,
    isGoodFacePosition
} from "@/lib/mediapipe";
import {TRIANGULATION} from "@/lib/triangulation";
import {FaceMesh, NormalizedLandmark, Results as FaceMeshResults} from "@mediapipe/face_mesh";
import {Camera} from "@mediapipe/camera_utils";
import {drawConnectors, drawLandmarks} from "@mediapipe/drawing_utils";

type MeshMode = "wireframe" | "filled";
type MirrorStrategy = "css" | "none" | "canvas"; // "css" empfohlen

type Props = {
    width?: number;
    height?: number;
    mode?: MeshMode;
    selfieMode?: boolean;
    mirror?: MirrorStrategy;
    showVideo?: boolean;
    lineWidth?: number;
    onResult?: (data: { snapshot?: string; brightness?: number; noise?: number; sharpness?: number }) => void;
};

export default function FaceMeshCanvas({
                                           width = 640,
                                           height = 480,
                                           mode = "wireframe",
                                           selfieMode = true,
                                           mirror = "css",
                                           showVideo = false,
                                           lineWidth = 1.25,
                                           onResult,
                                       }: Props) {
    const [quality, setQuality] = useState<{ brightness: number; noise: number, sharpness: number }>({brightness: 0, noise: 0, sharpness: 0});
    const videoRef = useRef<HTMLVideoElement | null>(null);
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const cameraRef = useRef<InstanceType<typeof Camera> | null>(null);
    const mpRef = useRef<{
        faceMesh: FaceMesh;
        drawConnectors: typeof drawConnectors;
        drawLandmarks: typeof drawLandmarks;
        FACEMESH_TESSELATION: readonly [number, number][] | readonly number[];
        FACEMESH_FACE_OVAL: readonly [number, number][];
    } | null>(null);
    const [ready, setReady] = useState(false);

    // Canvas EINMAL korrekt auf Displaygröße + DPR konfigurieren
    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;

        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
        canvas.style.width = `${width}px`;
        canvas.style.height = `${height}px`;

        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        // Alle Zeichenkoordinaten ab jetzt in CSS-Pixeln (width/height)
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.imageSmoothingEnabled = true;
    }, [width, height]);

    // ——— Rendering ———
    const handleResults = useCallback((results: FaceMeshResults) => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext("2d",{ willReadFrequently: true });
        if (!ctx) return;

        const W = width;
        const H = height;

        // Echte Frame-Maße (vom WASM-Output)
        const iw = results.image?.width ?? W;
        const ih = results.image?.height ?? H;

        // "Contain" (Letterbox) – identisch für Bild & Landmarks
        const s = Math.min(W / iw, H / ih);
        const dispW = iw * s;
        const dispH = ih * s;
        const offX = (W - dispW) / 2;
        const offY = (H - dispH) / 2;

        ctx.clearRect(0, 0, W, H);

        const faces: NormalizedLandmark[][] | undefined = results.multiFaceLandmarks;
        if (!faces || faces.length === 0) return;

        // Normierte Landmark -> Canvas-Pixel (inkl. Offsets)
        const toXY = (p: NormalizedLandmark): readonly [number, number] => [
            p.x * iw * s + offX,
            p.y * ih * s + offY,
        ];

        ctx.lineJoin = "round";
        ctx.lineCap = "round";

        if (mode === "wireframe") {
            // 🔧 WICHTIG: FACEMESH_TESSELATION robust iterieren
            const CONN = mpRef.current?.FACEMESH_TESSELATION;
            if (!CONN) return;

            for (const landmarks of faces) {
                ctx.fillStyle = "rgba(255, 255, 255, 0.1)";
                ctx.strokeStyle = "rgba(255, 255, 255, 0.1)";
                ctx.lineWidth = Math.max(0.5, lineWidth - 0.25);

                if (Array.isArray(CONN[0])) {
                    // Struktur: Array<[i,j]>
                    for (const pair of CONN as Array<[number, number]>) {
                        const a = landmarks[pair[0]];
                        const b = landmarks[pair[1]];
                        if (!a || !b) continue;
                        const [ax, ay] = toXY(a);
                        const [bx, by] = toXY(b);
                        ctx.beginPath();
                        ctx.moveTo(ax, ay);
                        ctx.lineTo(bx, by);
                        ctx.stroke();
                    }
                } else {
                    // Struktur: flaches number[] mit i,j,i,j,…
                    const arr = CONN as number[];
                    for (let i = 0; i < arr.length; i += 2) {
                        const a = landmarks[arr[i]];
                        const b = landmarks[arr[i + 1]];
                        if (!a || !b) continue;
                        const [ax, ay] = toXY(a);
                        const [bx, by] = toXY(b);
                        ctx.beginPath();
                        ctx.moveTo(ax, ay);
                        ctx.lineTo(bx, by);
                        ctx.stroke();
                    }
                }
            }
        } else {
            // Gefülltes Mesh über TRIANGULATION (Tripel)
            ctx.fillStyle = "rgba(0, 192, 255, 0.18)";
            ctx.strokeStyle = "rgba(0, 192, 255, 0.8)";
            ctx.lineWidth = Math.max(0.5, lineWidth - 0.25);
            for (const landmarks of faces) {
                for (let i = 0; i < TRIANGULATION.length; i += 3) {
                    const a = landmarks[TRIANGULATION[i]];
                    const b = landmarks[TRIANGULATION[i + 1]];
                    const c = landmarks[TRIANGULATION[i + 2]];
                    if (!a || !b || !c) continue;

                    const [ax, ay] = toXY(a);
                    const [bx, by] = toXY(b);
                    const [cx, cy] = toXY(c);

                    ctx.beginPath();
                    ctx.moveTo(ax, ay);
                    ctx.lineTo(bx, by);
                    ctx.lineTo(cx, cy);
                    ctx.closePath();
                    ctx.fill();
                    ctx.stroke();
                }
            }
        }

        const sampleW = 640;
        const sampleH = 480;
        const tmp = document.createElement("canvas");
        tmp.width = sampleW;
        tmp.height = sampleH;
        const tctx = tmp.getContext("2d",{ willReadFrequently: true })!;
        tctx.drawImage(results.image, 0, 0, sampleW, sampleH);

        const brightness = getAverageBrightness(tctx, sampleW, sampleH);
        const noise = estimateNoise(tctx, sampleW, sampleH);
        const sharpness = estimateSharpness(tctx, sampleW, sampleH);

        setQuality({brightness, noise, sharpness});

        if (results.multiFaceLandmarks?.length > 0) {
            const lm = results.multiFaceLandmarks[0];
            const goodFace = isGoodFacePosition(lm);

            // if (goodFace) {
            //     // ein Bild machen
            //     const canvas = canvasRef.current;
            //     if (canvas) {
            //         const dataUrl = canvas.toDataURL("image/png");
            //         onResult?.({ snapshot: dataUrl });
            //         console.log("📸 Auto Snapshot erstellt!");
            //     }
            // }
        }

    }, [height, width, lineWidth, mode]);

    useEffect(() => {
        let stopped = false;

        const videoEl = videoRef.current;     // ✅ fix
        const camera = cameraRef.current;     // ✅ fix
        const mp = mpRef.current;             // ✅ fix

        (async () => {
            try {
                const {
                    faceMesh,
                    drawConnectors,
                    drawLandmarks,
                    FACEMESH_TESSELATION,
                    FACEMESH_FACE_OVAL,
                    Camera,
                } = await createFaceMesh({selfieMode, onResults: handleResults});

                if (stopped) return;

                mpRef.current = {
                    faceMesh,
                    drawConnectors,
                    drawLandmarks,
                    FACEMESH_TESSELATION,
                    FACEMESH_FACE_OVAL,
                };

                const video = videoRef.current!;
                video.srcObject = await navigator.mediaDevices.getUserMedia({
                    video: {width, height, facingMode: selfieMode ? "user" : "environment"},
                    audio: false,
                });
                await video.play();

                cameraRef.current = new Camera(video, {
                    width,
                    height,
                    onFrame: async () => {
                        await faceMesh.send({image: video});
                    },
                });

                cameraRef.current?.start();
                setReady(true);
            } catch (err) {
                console.error("FaceMesh init failed:", err);
                setReady(false);
            }
        })();

        return () => {
            stopped = true;

            try {
                camera?.stop();
            } catch (e) {
                console.warn("Camera stop failed", e);
            }

            const stream = videoEl?.srcObject as MediaStream | null;
            stream?.getTracks().forEach((t) => t.stop());

            try {
                mp?.faceMesh.close();
            } catch (e) {
                console.warn("FaceMesh close failed", e);
            }
        };
    }, [width, height, selfieMode, handleResults]);

    const containerStyle: React.CSSProperties =
        mirror === "css"
            ? {width, height, transform: "scaleX(-1)"}
            : {width, height};

    return (
        <div className="flex flex-col gap-3">
            <div className="relative" style={containerStyle}>
                <video
                    ref={videoRef}
                    width={width}
                    height={height}
                    playsInline
                    muted
                    className={showVideo ? "block scale-x-[-1]" : "hidden"}
                />
                <canvas
                    ref={canvasRef}
                    className="absolute top-0 left-0"
                    // width/height werden im Mount-Effect gesetzt (Hi-DPI)
                />
            </div>
            <div className="text-sm text-gray-500">
                <div className="text-sm text-gray-500">
                    Status: {ready ? "bereit" : "initialisiere…"} |
                    Mode: {mode} | Mirror: {mirror} | Selfie: {String(selfieMode)}<br/>
                    {quality && (
                        <>Brightness: {quality.brightness.toFixed(1)} | Noise: {quality.noise.toFixed(1)} |
                            Sharpness: {quality.sharpness.toFixed(1)}</>
                    )}
                </div>
            </div>
        </div>
    );
}
