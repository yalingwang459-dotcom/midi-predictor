export class SampleBank {
  constructor() {
    this.loading = new Map();
  }
  async load(context, instrument) {
    if (instrument === "drums") return null;
    if (!this.loading.has(instrument)) {
      const job = (async () => {
        const res = await fetch(`/soundfonts/${instrument}.json`);
        if (!res.ok)
          throw Error(`乐器采样 ${instrument} 加载失败，请确认完整下载了项目`);
        const entries = Object.entries(await res.json());
        if (!entries.length || entries.length > 40) throw Error("音源格式无效");
        const buffers = await Promise.all(
          entries.map(async ([pitch, url]) => {
            if (
              !/^data:audio\/mp3;base64,/.test(url) ||
              !Number.isInteger(+pitch)
            )
              throw Error("音源采样格式无效");
            const binary = atob(url.split(",")[1]);
            const bytes = Uint8Array.from(binary, (c) => c.charCodeAt(0));
            return {
              root: +pitch,
              buffer: await context.decodeAudioData(bytes.buffer),
            };
          }),
        );
        return buffers.sort((a, b) => a.root - b.root);
      })();
      this.loading.set(instrument, job);
      job.catch(() => this.loading.delete(instrument));
    }
    return this.loading.get(instrument);
  }
  closest(buffers, pitch) {
    return buffers?.reduce((a, b) =>
      Math.abs(b.root - pitch) < Math.abs(a.root - pitch) ? b : a,
    );
  }
}
