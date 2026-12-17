/** Keeps the unsent tail of one LLM response. The completion callback supplies
 * the entire answer, so only text beyond the submitted prefix can be enqueued. */
export class StreamingReplySpeech {
  private pending: string = '';
  private submitted: string = '';
  private closed: boolean = false;

  get hasAudio(): boolean { return this.submitted.length > 0; }

  append(delta: string, enqueue: (text: string) => boolean): void {
    if (this.closed) return;
    this.pending += delta;
    let end: number = this.findBoundary();
    while (end > 0 && this.send(this.pending.substring(0, end), enqueue)) {
      this.pending = this.pending.substring(end);
      end = this.findBoundary();
    }
  }

  finish(fullText: string, enqueue: (text: string) => boolean): void {
    if (this.closed) return;
    this.closed = true;
    if (fullText) {
      const prefix: string = this.submitted.trimStart();
      const final: string = fullText.trimStart();
      // If a backend rewrites text already spoken, preserve the order of the
      // observed stream instead of replaying its revised full answer.
      const tail: string = final.startsWith(prefix) ? final.substring(prefix.length) : this.pending;
      this.send(tail, enqueue);
    }
    this.pending = '';
  }

  private send(raw: string, enqueue: (text: string) => boolean): boolean {
    const text: string = raw.trim();
    if (text && !enqueue(text)) return false;
    this.submitted += raw;
    return true;
  }

  private findBoundary(): number {
    for (let i: number = 0; i < this.pending.length; i++) {
      const ch: string = this.pending.charAt(i);
      const after: string = this.pending.charAt(i + 1);
      const endsEnglishSentence: boolean = ch === '.' && (after === ' ' || after === '\n');
      const sentenceEnd: boolean = '。！？!?；;\n'.includes(ch) || endsEnglishSentence;
      if (!sentenceEnd && !'，、,'.includes(ch)) continue;

      // A comma between digits can be a thousands separator.
      const before: string = this.pending.charAt(i - 1);
      if (ch === ',' && before >= '0' && before <= '9' && (!after || (after >= '0' && after <= '9'))) continue;

      // List numbering is preserved in the text but does not count towards
      // the minimum length. Only the first Chinese clause takes the early
      // comma boundary. Later spans prefer whole sentences.
      const content: string = this.pending.substring(0, i).trim().replace(/^\d+[.、)]\s*/, '');
      if (sentenceEnd && content.length >= 3) return i + 1;
      if (sentenceEnd) continue;
      if (this.hasAudio && content.length >= 43) return i + 1;
      if (!this.hasAudio && (content.length >= 15 ||
        (ch === '，' && (content.match(/[\u3400-\u9fff]/g) ?? []).length >= 8))) {
        return i + 1;
      }
    }
    return 0;
  }
}
