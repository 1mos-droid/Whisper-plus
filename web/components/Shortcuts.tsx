"use client";

import { Dialog, Kbd } from "./ui";

const GROUPS: { title: string; keys: [React.ReactNode, string][] }[] = [
  {
    title: "Listening",
    keys: [
      [<Kbd key="a">Space</Kbd>, "Play or pause"],
      [<><Kbd>←</Kbd> <Kbd>→</Kbd></>, "Back or forward 5 seconds"],
      [<><Kbd>Shift</Kbd> <Kbd>←</Kbd> <Kbd>→</Kbd></>, "Previous or next sentence"],
      [<><Kbd>[</Kbd> <Kbd>]</Kbd></>, "Slower or faster"],
      [<Kbd key="f">F</Kbd>, "Follow the playhead on or off"],
    ],
  },
  {
    title: "Correcting",
    keys: [
      ["Click a word", "Hear it, with 1.5 s either side"],
      [<><Kbd>Shift</Kbd> + click</>, "Select a phrase"],
      [<Kbd key="n">N</Kbd>, "Check next: the next doubtful word or skipped stretch"],
      [<Kbd key="e">E</Kbd>, "Correct the word being played"],
      [<Kbd key="enter">Enter</Kbd>, "Save the correction"],
      [<Kbd key="esc">Esc</Kbd>, "Close the editor"],
      [<><Kbd>Ctrl</Kbd> <Kbd>F</Kbd></>, "Find in the transcript"],
      [<Kbd key="c">C</Kbd>, "Show doubtful words"],
    ],
  },
  {
    title: "In a meeting",
    keys: [
      [<Kbd key="m">M</Kbd>, "Mark this moment as important"],
      [<Kbd key="n">N</Kbd>, "Write a note"],
      [<Kbd key="p">P</Kbd>, "Pause or resume recording"],
    ],
  },
  {
    title: "Anywhere",
    keys: [[<Kbd key="q">?</Kbd>, "This list"]],
  },
];

export function ShortcutsDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  return (
    <Dialog open={open} onClose={onClose} title="Keyboard shortcuts">
      <div className="grid gap-6 sm:grid-cols-2">
        {GROUPS.map((g) => (
          <section key={g.title}>
            <h3 className="mb-2 text-[12px] font-semibold tracking-wider text-muted uppercase">{g.title}</h3>
            <dl className="space-y-2">
              {g.keys.map(([k, v], i) => (
                <div key={i} className="flex items-center justify-between gap-4 text-sm">
                  <dt className="text-ink-2">{v}</dt>
                  <dd className="flex shrink-0 items-center gap-1 text-[12px] text-muted">{k}</dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
      </div>
    </Dialog>
  );
}
