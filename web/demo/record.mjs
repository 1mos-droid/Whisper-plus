// Records the meeting-mode demo: screenshots and a video of the real app in
// Chrome, with web/demo/meeting.wav played in as the microphone.
//
// The app must already be running (npm start) with the Python pipeline
// installed. Run on GitHub by .github/workflows/demo.yml, or locally:
//
//   ./make_meeting.sh meeting.wav
//   python stand_in_notes.py 8765 &          # or set GROQ_API_KEY for real notes
//   npm i --no-save playwright && npx playwright install chromium
//   node record.mjs http://127.0.0.1:3000 meeting.wav out/
//
// What is real: the pages, the browser's audio capture and upload, live
// transcription by Parakeet, the speaker labels. What is not: the
// "microphone" is a file of synthetic voices, and without GROQ_API_KEY the
// notes come from stand_in_notes.py (fixed text, real times).
import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";

const base = process.argv[2] || "http://127.0.0.1:3000";
const wav = resolve(process.argv[3] || "meeting.wav");
const out = resolve(process.argv[4] || "out");
mkdirSync(out, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function api(path, init) {
  const r = await fetch(base + path, init);
  if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`);
  return r.json();
}
const json = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// 1. who writes the notes
if (process.env.GROQ_API_KEY) {
  await api("/api/settings/notes", json("PUT", { provider: "groq", model: "openai/gpt-oss-120b", api_key: process.env.GROQ_API_KEY }));
  console.log("notes: Groq, openai/gpt-oss-120b");
} else {
  await api("/api/settings/notes", json("PUT", { provider: "openai", url: "http://127.0.0.1:8765/v1", model: "stand-in" }));
  console.log("notes: stand-in (fixed text, real times)");
}

// 2. warm up: the first meeting loads the speech model; do that off camera
{
  const m = await api("/api/meetings", json("POST", { mode: "room", title: "Warm-up" }));
  await fetch(`${base}/api/meetings/${m.id}/audio?offset=0`, { method: "POST", body: new Uint8Array(32000) });
  for (let i = 0; i < 240; i++) {
    const d = await api(`/api/meetings/${m.id}`);
    if (d.live?.state === "live") break;
    await sleep(500);
  }
  // delete it while live: no after-meeting run is queued, so the list stays clean
  await api(`/api/meetings/${m.id}`, { method: "DELETE" });
  console.log("speech model loaded");
}

const browser = await chromium.launch({
  args: [
    "--use-fake-ui-for-media-stream", // allow the microphone without a prompt
    "--use-fake-device-for-media-stream",
    `--use-file-for-fake-audio-capture=${wav}`, // the "microphone" plays this file
    "--autoplay-policy=no-user-gesture-required",
  ],
});
const size = { width: 1440, height: 900 };
const context = await browser.newContext({
  viewport: size,
  deviceScaleFactor: 1,
  colorScheme: "light",
  permissions: ["microphone"],
  recordVideo: { dir: join(out, "video"), size },
});
const page = await context.newPage();
const shot = async (name, opts = {}) => {
  await page.screenshot({ path: join(out, name), ...opts });
  console.log("screenshot", name);
};
const t0 = Date.now();
const mark = (what) => console.log(`${((Date.now() - t0) / 1000).toFixed(1)}s ${what}`);

// 3. the start screen
await page.goto(base + "/meet");
await page.getByRole("button", { name: /Start recording/ }).waitFor();
await page.locator("#meet-title").fill("");
await page.locator("#meet-title").blur();
await page.mouse.move(0, 0);
await sleep(1500);
await shot("01-start.png");

// 4. recording
await page.getByRole("button", { name: /Start recording/ }).click();
await page.waitForURL(/\/m\/m/);
mark("recording");
// a partial line (grey, still being heard) next to final text
let gotPartial = false;
for (let i = 0; i < 150 && !gotPartial; i++) {
  // a partial still being heard, not the leftover of the line just written
  const finals = await page.locator("[data-seg]").allInnerTexts();
  const partial = await page.locator("p.italic").allInnerTexts();
  const last = (finals[finals.length - 1] || "").trim();
  if (finals.length >= 1 && partial.some((t) => t.trim() && !last.endsWith(t.trim()))) gotPartial = true;
  else await sleep(150);
}
await shot("02-live.png");
mark(`live (partial seen: ${gotPartial})`);

// mark a moment and type a note, as you would in a meeting
await page.keyboard.press("m");
await sleep(800);
await page.locator("#note-input").fill("Check the launch date with Ama");
await page.locator("#note-input").press("Enter");
await page.locator("body").click({ position: { x: 5, y: 5 } });

// wait for the whole meeting to be said
for (let i = 0; i < 300; i++) {
  if ((await page.locator("[data-seg]").count()) >= 6) break;
  await sleep(200);
}
await sleep(2500);
await shot("03-live-transcript.png");
mark("all six lines in");

// 5. end it
await page.getByRole("button", { name: /End meeting/ }).first().click();
await page.getByRole("button", { name: /End and write the notes/ }).click();
mark("ended");
await page.getByText("Writing the notes").waitFor({ timeout: 30000 }).catch(() => {});
await sleep(400);
await shot("04-writing.png");
await page.getByText("Action items").first().waitFor({ timeout: 120000 });
await sleep(1500);
mark("notes written");
await shot("05-notes.png");

// play one action item's moment
const chip = page.locator("button[title^='Hear it at']").first();
if (await chip.count()) {
  await chip.click();
  await sleep(3500);
  await shot("06-playing.png");
}

// 6. the full pass adds speaker labels, then the notes are written again
await page.getByRole("link", { name: /Correct the transcript/ }).waitFor({ timeout: 300000 }).catch(() => {});
await sleep(4000);
mark("full transcript ready");
await shot("07-notes-final.png");
await page.waitForTimeout(1000);
await context.close(); // saves the video

// 7. stills without video: dark theme, settings, a phone
const still = await browser.newContext({ viewport: size, colorScheme: "dark" });
const p2 = await still.newPage();
await p2.goto(base + "/meet");
await p2.evaluate(() => localStorage.setItem("wp-theme", "dark"));
const list = await (await fetch(base + "/api/meetings")).json();
const id = list.meetings[0]?.id;
await p2.goto(`${base}/m/${id}`);
await p2.getByText("Action items").first().waitFor({ timeout: 30000 });
await sleep(1500);
await p2.screenshot({ path: join(out, "08-notes-dark.png") });
await p2.evaluate(() => localStorage.setItem("wp-theme", "light"));
await p2.goto(base + "/system");
await p2.locator("#notes").waitFor();
// show the Groq choice (not saved): that is what most people pick
await p2.locator("#notes").getByRole("radio", { name: "Groq (free)" }).click();
await sleep(1500);
await p2.locator("#notes").screenshot({ path: join(out, "09-settings.png") });
await still.close();

const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
const p3 = await phone.newPage();
await p3.goto(`${base}/m/${id}`);
await p3.getByText("Action items").first().waitFor({ timeout: 30000 });
await sleep(1500);
await p3.screenshot({ path: join(out, "10-phone.png") });
await phone.close();
await browser.close();
console.log("done");
