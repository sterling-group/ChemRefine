// biome-ignore lint/correctness/noUnusedVariables: composed by builder
function publicationStudio() {
  let sequence = 0,
    toast;
  const fresh = () => ({
    title: "Study report",
    source: "panels",
    run: "example",
    revision: "",
    step: 1,
    notes: "",
    refs: "",
    columns: 2,
    panels: [],
  });
  const label = (s, n) =>
    String(s || "")
      .trim()
      .slice(0, n);
  return {
    pub: {
      spec: fresh(),
      folder: "~",
      message: "",
      error: "",
      preview: null,
      result: null,
      busy: false,
      page: 0,
    },
    pubNotify(note) {
      this.pub.message = note;
      clearTimeout(toast);
      toast = setTimeout(() => {
        this.pub.message = "";
      }, 6000);
    },
    pubTouch() {
      sequence++;
      Object.assign(this.pub, { preview: null, result: null, error: "", page: 0 });
    },
    async pubFromRun() {
      if (!this.catalog.selected) return;
      const p = this.pub.spec;
      this.pubTouch();
      Object.assign(p, {
        revision: this.catalog.selected,
        step: this.catalog.stepIndex + 1,
        source: "archive",
        title: label(this.catalog.detail?.summary?.label || "Study report", 100),
      });
      await this.showPage("publication");
    },
    async pubFromTransfer() {
      this.pubTouch();
      Object.assign(this.pub.spec, {
        run: this.way.data?.id || "example",
        source: "transfer",
        title: "Hydrogen atom transfer · H + H₂ → H₂ + H",
      });
      await this.showPage("publication");
    },
    pubNote(title, text) {
      const p = this.pub.spec,
        s = [p.notes, String(title), String(text)].filter(Boolean).join("\n");
      if (s.length > 6000) {
        this.pubNotify("Notes are full. Shorten the text in Publication.");
        return;
      }
      p.notes = s;
      this.pubTouch();
      this.pubNotify("Findings added to Publication.");
    },
    async pubCanvas(canvas, title, caption = "") {
      try {
        const p = this.pub.spec;
        let image = canvas;
        if (typeof canvas === "string" && canvas.startsWith("data:image/svg+xml;base64,")) {
          const img = new Image();
          img.src = canvas;
          await img.decode();
          const c = document.createElement("canvas");
          const ratio = Math.min(3200 / img.naturalWidth, 2600 / img.naturalHeight);
          c.width = Math.round(img.naturalWidth * ratio);
          c.height = Math.round(img.naturalHeight * ratio);
          c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
          image = c;
        }
        if (image?.toDataURL) image = image.toDataURL("image/png");
        if (!image?.startsWith?.("data:image/png;base64,"))
          throw new Error("Wait until the figure finishes drawing.");
        if (
          p.panels.length >= 12 ||
          image.length > 16 * 1024 ** 2 ||
          image.length + p.panels.reduce((a, x) => a + x.image.length, 0) > 45 * 1024 ** 2
        )
          throw new Error("The publication is full. Save the current set or remove a panel.");
        this.pubTouch();
        p.panels.push({ image, title: label(title, 100) || "Panel", caption: label(caption, 600) });
        this.pubNotify(
          "Panel " + String.fromCharCode(64 + p.panels.length) + " added to Publication.",
        );
      } catch (e) {
        this.pubNotify(e.message);
      }
    },
    pubEdit(i, step) {
      this.pubTouch();
      const panels = this.pub.spec.panels;
      const [item] = panels.splice(i, 1);
      if (step) panels.splice(i + step, 0, item);
    },
    pubNew() {
      if (!window.confirm("Clear the current report and panel set? Saved files stay on disk."))
        return;
      this.pubTouch();
      this.pub.spec = fresh();
    },
    async pubOpen() {
      if (!this.pub.preview && this.pub.spec.source !== "panels") await this.pubBuild();
    },
    async pubBuild(save = false) {
      const p = this.pub;
      if (p.busy || (save && !p.preview)) return;
      const request = JSON.parse(JSON.stringify(p.spec)),
        stamp = ++sequence;
      p.busy = true;
      p.error = "";
      p.result = null;
      try {
        if (save)
          Object.assign(request, {
            folder: p.folder.trim(),
            approval: p.preview.approval,
            confirm: true,
          });
        const reply = await this.studioPost("research/" + (save ? "export" : "paper"), request);
        if (save) {
          p.result = reply;
          this.pubNotify("Report saved in " + reply.path);
        } else if (stamp === sequence) {
          p.preview = reply;
          p.page = 0;
        }
      } catch (e) {
        if (stamp === sequence) p.error = e.message;
      } finally {
        p.busy = false;
      }
    },
  };
}
