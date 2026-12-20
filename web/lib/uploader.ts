// No imports: tests load this file on its own (web/tests).

/** Sends audio in order, one piece at a time, retrying until the server has it.
 *  Every piece carries the byte offset it starts at, so a retry is never
 *  stored twice and nothing is silently skipped. */
export class Uploader {
  private queue: Uint8Array[] = [];
  private queued = 0; // bytes waiting
  private offset: number;
  private sending = false;
  private stopped = false;
  private delay = 500;
  failing = false;
  ended = false; // the server says the meeting is over
  onChange: () => void = () => {};

  constructor(
    private id: string,
    startAt: number,
    private bytesPerSecond: number,
  ) {
    this.offset = startAt;
  }

  /** Seconds of audio recorded here but not yet stored on the server. */
  get waitingSeconds() {
    return this.queued / this.bytesPerSecond;
  }

  push(data: Uint8Array) {
    if (this.stopped || data.byteLength === 0) return;
    this.queue.push(data);
    this.queued += data.byteLength;
    void this.pump();
  }

  /** Resolves once everything recorded so far is on the server (or it gave up). */
  async flush(timeoutMs = 20000) {
    const until = Date.now() + timeoutMs;
    while ((this.queued > 0 || this.sending) && Date.now() < until && !this.ended) {
      void this.pump();
      await new Promise((r) => setTimeout(r, 100));
    }
    return this.queued === 0;
  }

  stop() {
    this.stopped = true;
  }

  private async pump() {
    if (this.sending || this.queue.length === 0 || this.ended) return;
    this.sending = true;
    try {
      while (this.queue.length > 0 && !this.ended) {
        // merge what's waiting (after an outage) into pieces of up to ~4 s
        let size = 0;
        let k = 0;
        while (k < this.queue.length && size + this.queue[k].byteLength <= this.bytesPerSecond * 4) {
          size += this.queue[k].byteLength;
          k++;
        }
        k = Math.max(k, 1);
        const parts = this.queue.slice(0, k);
        const body = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
        let at = 0;
        for (const p of parts) {
          body.set(p, at);
          at += p.byteLength;
        }
        let res: Response | null = null;
        try {
          res = await fetch(`/api/meetings/${this.id}/audio?offset=${this.offset}`, {
            method: "POST",
            headers: { "Content-Type": "application/octet-stream" },
            body,
          });
        } catch {
          res = null;
        }
        if (res && res.ok) {
          this.queue.splice(0, k);
          this.queued -= body.byteLength;
          this.offset += body.byteLength;
          this.delay = 500;
          if (this.failing) {
            this.failing = false;
          }
          this.onChange();
          continue;
        }
        if (res && res.status === 409) {
          const data = (await res.json().catch(() => ({}))) as { bytes?: number; error?: string };
          if (typeof data.bytes === "number") {
            // The server's recording is a different length from ours. Carry
            // on from where it is: a lost reply means it already has the
            // piece; a gap means a piece was lost and can't be put back.
            const have = data.bytes;
            if (have > this.offset) {
              let skip = have - this.offset;
              while (skip > 0 && this.queue.length) {
                const first = this.queue[0];
                if (first.byteLength <= skip) {
                  skip -= first.byteLength;
                  this.queued -= first.byteLength;
                  this.queue.shift();
                } else {
                  this.queue[0] = first.subarray(skip);
                  this.queued -= skip;
                  skip = 0;
                }
              }
            }
            this.offset = have;
            continue;
          }
          this.ended = true; // "this meeting has ended"
          this.onChange();
          break;
        }
        // offline or the server is restarting: keep the audio and try again
        this.failing = true;
        this.onChange();
        await new Promise((r) => setTimeout(r, this.delay));
        this.delay = Math.min(this.delay * 2, 5000);
      }
    } finally {
      this.sending = false;
    }
  }
}

