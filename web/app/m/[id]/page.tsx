"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import { LiveView } from "@/components/meet/LiveView";
import { NotesView } from "@/components/meet/NotesView";
import { Spinner } from "@/components/ui";
import { meetApi, useMeetingStream } from "@/lib/meet";

export default function MeetingPage() {
  const { id } = useParams<{ id: string }>();
  const { meeting, connected, missing, patch } = useMeetingStream(id);
  const [notesReady, setNotesReady] = useState<boolean | null>(null);
  useEffect(() => {
    meetApi.noteSettings().then((s) => setNotesReady(s.ready), () => {});
  }, []);
  useEffect(() => {
    if (meeting) document.title = `${meeting.status === "live" ? "● " : ""}${meeting.title} · whisper+`;
  }, [meeting?.title, meeting?.status, meeting]);

  if (missing) {
    return (
      <div className="mx-auto max-w-xl px-6 py-28 text-center">
        <p className="font-display text-4xl">Nothing here</p>
        <p className="mt-2 text-muted">This meeting was deleted, or the link is wrong.</p>
        <Link href="/meet" className="mt-6 inline-block underline underline-offset-4">
          Back to meetings
        </Link>
      </div>
    );
  }
  if (!meeting) {
    return (
      <div className="flex justify-center py-32">
        <Spinner />
      </div>
    );
  }
  if (meeting.status === "live") {
    return <LiveView meeting={meeting} connected={connected} patch={patch} notesReady={notesReady} />;
  }
  return <NotesView meeting={meeting} patch={patch} />;
}
