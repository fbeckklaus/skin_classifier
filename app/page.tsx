// app/page.tsx
"use client"
import FaceMeshCanvas from "@/components/FaceMeshCanvas";

export default function Page() {
    return (
        <main className="min-h-dvh p-6">
            <h1 className="text-2xl font-semibold mb-4">MediaPipe FaceMesh (Next.js)</h1>
            <FaceMeshCanvas
                showVideo={true}
            />
        </main>
    );
}
