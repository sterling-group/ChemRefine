// biome-ignore lint/correctness/noUnusedVariables: app.js instantiates this Alpine component.
function visualStudio(workspace = "visuals") {
  // Keep the raw grids, selected files and WebGL context outside Alpine's data proxies.
  let viewer = null,
    grid = null,
    potential = null,
    fieldReply = null,
    spectrumText = "",
    chart = null;
  let serial = 0,
    plotStamp = "",
    spectrumSpec = null;
  const files = { cube: null, potential: null };
  const mb = 1024 * 1024;
  const signed = (kind) => ["orbital", "homo", "lumo", "spin", "nocv"].includes(kind);
  const label = {
    orbital: "Orbital",
    homo: "HOMO",
    lumo: "LUMO",
    density: "Electron density",
    spin: "Spin density",
    esp: "Electrostatic potential",
  };
  function floats(encoded) {
    const raw = atob(encoded),
      src = Uint8Array.from(raw, (c) => c.charCodeAt(0));
    const data = new DataView(src.buffer),
      out = new Float32Array(src.length / 4);
    for (let i = 0; i < out.length; i++) out[i] = data.getFloat32(i * 4, true);
    return out;
  }
  function encode(bytes) {
    const chunks = [];
    for (let i = 0; i < bytes.length; i += 16384)
      chunks.push(String.fromCharCode(...bytes.subarray(i, i + 16384)));
    return btoa(chunks.join(""));
  }
  function volume(lib, info, values) {
    const vec = ([x, y, z]) => ({ x, y, z });
    const v = new lib.VolumeData("", "");
    v.origin = vec(info.origin);
    v.unit = vec(info.units);
    v.size = vec(info.shape);
    v.data = values;
    return v;
  }
  function complexity(values, level, dims) {
    // Bound the worst-case mesh size before marching a noisy or adversarial field.
    const z = dims[2],
      plane = z * dims[1];
    const inside = (value) => (level > 0 ? value > level : value < level);
    let n = 0;
    for (let i = 0; i < values.length; i++) {
      const p = inside(values[i]);
      if (i % z && inside(values[i - 1]) !== p) n++;
      if (i % plane >= z && inside(values[i - z]) !== p) n++;
      if (i >= plane && inside(values[i - plane]) !== p) n++;
      if (n > 120000) return false;
    }
    return n > 0;
  }
  function slice(canvas, v, maxSize) {
    const [w, h, d] = v.info.shape;
    const [dx, dy] = v.info.units;
    const ratio = (w * dx) / (h * dy),
      bounds = ratio > 1 ? [maxSize, maxSize / ratio] : [maxSize * ratio, maxSize];
    canvas.width = Math.max(1, Math.round(bounds[0]));
    canvas.height = Math.max(1, Math.round(bounds[1]));
    const temp = document.createElement("canvas");
    temp.width = w;
    temp.height = h;
    const c = temp.getContext("2d");
    const img = c.createImageData(w, h);
    for (let x = 0; x < w; x++)
      for (let y = 0; y < h; y++) {
        const i = (x * h + y) * d + v.plane;
        const level = (potential || grid)[i];
        const scale = Math.min(1, Math.abs(level) / v.span);
        const rgb = potential
          ? level < 0
            ? [188, 42, 30]
            : [31, 88, 179]
          : level < 0
            ? [193, 75, 31]
            : [5, 121, 130];
        const j = ((h - 1 - y) * w + x) * 4;
        for (let k = 0; k < 3; k++) img.data[j + k] = Math.round(255 + (rgb[k] - 255) * scale);
        img.data[j + 3] = 255;
      }
    c.putImageData(img, 0, 0);
    const target = canvas.getContext("2d");
    target.imageSmoothingEnabled = false;
    target.drawImage(temp, 0, 0, canvas.width, canvas.height);
  }
  function stamp(v) {
    return JSON.stringify([v.view, v.level, v.span, v.opacity, v.plane, v.molecule]);
  }
  function captureImage(v, maxSize) {
    const canvas = document.createElement("canvas");
    let camera = [];
    if (v.view === "slice") slice(canvas, v, maxSize);
    else {
      camera = viewer.getView().slice(0, 8);
      const original = viewer.getCanvas();
      const ratio = original.width / original.height;
      const width = ratio >= 1 ? maxSize : Math.max(1, Math.round(maxSize * ratio));
      const height = ratio <= 1 ? maxSize : Math.max(1, Math.round(maxSize / ratio));
      const ratioDpi = Math.max(1, original.width / Math.max(1, original.clientWidth));
      try {
        viewer.setWidth(Math.round(width / ratioDpi));
        viewer.setHeight(Math.round(height / ratioDpi));
        viewer.render();
        const src = viewer.getCanvas();
        canvas.width = width;
        canvas.height = height;
        canvas.getContext("2d").drawImage(src, 0, 0, width, height);
      } finally {
        viewer.resize();
        viewer.render();
      }
    }
    return { canvas, camera };
  }
  function capture(v) {
    const { canvas, camera } = captureImage(v, 4096);
    const { width, height } = canvas;
    const pixels = canvas.getContext("2d").getImageData(0, 0, width, height).data;
    return {
      width,
      height,
      camera,
      rgba: encode(pixels),
      approval: fieldReply.approval,
      receipt: fieldReply.receipt,
      view: v.view,
      level: v.level,
      span: v.span,
      opacity: v.opacity,
      plane: v.plane,
      molecule: v.molecule,
    };
  }
  function spectrumRequest(v) {
    return {
      kind: v.specKind,
      mode: v.mode,
      text: spectrumText,
      width: v.mode === "trace" ? 0 : v.width,
      scale: v.mode === "trace" || v.specKind === "uv" ? 1 : v.scale,
    };
  }
  function nearest(points, x) {
    let left = 0,
      right = points.length - 1;
    while (left < right) {
      const mid = (left + right) >> 1;
      if (points[mid][0] < x) left = mid + 1;
      else right = mid;
    }
    return left > 0 && Math.abs(points[left - 1][0] - x) < Math.abs(points[left][0] - x)
      ? left - 1
      : left;
  }
  return {
    visuals: {
      tab: "field",
      kind: "orbital",
      linked: null,
      cubeName: "",
      potentialName: "",
      dataset: 1,
      info: null,
      view: "surface",
      level: 0.02,
      span: 1,
      opacity: 0.8,
      molecule: true,
      plane: 0,
      drawn: false,
      specKind: "ir",
      mode: "sticks",
      width: 12,
      scale: 1,
      source: "",
      spectrum: null,
      position: null,
      locked: false,
      busy: false,
      saving: false,
      error: "",
      message: "",
      folder: "~",
    },
    openVisuals() {
      const v = this.visuals;
      if (!this.desktopMode || this.staticMode || this.page !== "visuals") return;
      if (v.tab === "field" && v.info) this.$nextTick?.(() => this.visualDraw());
    },
    visualTab(tab) {
      const v = this.visuals;
      if (v.busy || v.saving) return;
      v.tab = tab;
      v.error = v.message = "";
      this.openVisuals();
    },
    visualName() {
      return label[this.visuals.kind];
    },
    visualPixels(canvas) {
      return encode(canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data);
    },
    visualSigned() {
      return signed(this.visuals.kind);
    },
    visualNumber(x) {
      return Number.isFinite(x) ? Number(x.toPrecision(5)).toString() : "—";
    },
    visualResetField() {
      serial++;
      const v = this.visuals;
      grid = potential = fieldReply = null;
      v.info = null;
      v.drawn = false;
      v.busy = false;
      v.error = v.message = "";
      // A hidden viewer has a zero-sized framebuffer. Redraw it only on a visible canvas.
      if (viewer && this.$refs?.fieldScene?.offsetWidth) {
        viewer.clear();
        if (workspace === "visuals") viewer.render();
      }
    },
    async visualLinked(kind, name, text, link) {
      const v = this.visuals;
      if (v.busy || v.saving || !text) return;
      if (
        (files.potential || (files.cube && !v.linked)) &&
        !window.confirm("Replace the active volume in Visuals?")
      )
        return;
      const switching =
        this.page === "visuals" &&
        v.tab === "field" &&
        v.info &&
        v.linked?.approval === link.approval;
      if (!switching) this.visualResetField();
      files.cube = new File([text], name, { type: "text/plain" });
      files.potential = null;
      Object.assign(v, {
        linked: link,
        tab: "field",
        view: "surface",
        kind,
        cubeName: name,
        potentialName: "",
        dataset: 1,
      });
      if (!switching) await this.showPage("visuals");
      if (this.page === "visuals") await this.visualRead(!!switching);
    },
    visualFile(input, key) {
      const file = input.files?.[0],
        v = this.visuals;
      if (!file || v.tab !== "field" || v.busy || v.saving) return;
      input.value = "";
      this.visualResetField();
      if (key === "cube") v.linked = null;
      files[key] = null;
      v[key + "Name"] = "";
      if (!file.size || file.size > 24 * mb) {
        v.error = "Choose a cube up to 24 MiB.";
        return;
      }
      files[key] = file;
      v[key + "Name"] = file.name;
      if (key === "cube") v.dataset = 1;
      if (files.cube && (v.kind !== "esp" || files.potential)) this.visualRead();
    },
    async visualRead(keepView = false) {
      const v = this.visuals;
      if (
        !this.desktopMode ||
        this.staticMode ||
        v.tab !== "field" ||
        v.busy ||
        v.saving ||
        !files.cube
      )
        return;
      this.visualResetField();
      const ticket = serial;
      v.busy = true;
      try {
        const spec = { kind: v.kind, dataset: v.dataset, cube: await files.cube.text() };
        if (spec.kind === "esp" && files.potential) spec.potential = await files.potential.text();
        if (ticket !== serial) return;
        const data = await this.api("POST", "/api/visuals/field", spec, {
          quiet: true,
          onFailure: (e) => {
            if (ticket === serial) v.error = e.error;
          },
        });
        if (ticket !== serial) return;
        if (!data?.receipt) {
          v.error ||= "Could not load the cube. Check the local connection.";
          return;
        }
        await this.visualMount(data, !keepView);
      } catch {
        if (ticket === serial)
          v.error = "Could not read this field. Use a text cube with a regular grid.";
      } finally {
        if (ticket === serial) v.busy = false;
      }
    },
    // Each workspace owns its camera, fields and ticket sequence. The signed
    // receipt can travel with its immutable data without copying the camera.
    visualSnapshot() {
      return grid && fieldReply
        ? {
            ...fieldReply,
            data: encode(new Uint8Array(grid.buffer)),
            potential: potential ? encode(new Uint8Array(potential.buffer)) : null,
          }
        : null;
    },
    visualCanvas() {
      const v = this.visuals;
      if (!v.drawn || plotStamp !== stamp(v)) return null;
      return captureImage(v, 2048).canvas;
    },
    async visualMount(data, reset = true) {
      const v = this.visuals;
      fieldReply = { receipt: data.receipt, approval: data.approval };
      grid = floats(data.data);
      potential = data.potential ? floats(data.potential) : null;
      const info = JSON.parse(data.receipt);
      v.info = info;
      v.kind = info.kind;
      v.plane = Math.floor(info.shape[2] / 2);
      v.level = info.level;
      v.span = Number(
        (info.span || Math.max(Math.abs(info.minimum), Math.abs(info.maximum))).toPrecision(6),
      );
      if (reset || workspace === "visuals") v.view = "surface";
      await this.$nextTick();
      await this.visualDraw(reset);
    },
    async visualDraw(reset = false) {
      const v = this.visuals,
        info = v.info,
        ticket = serial;
      if (!grid || !info || this.page !== workspace || v.tab !== "field") return;
      v.drawn = false;
      v.error = v.message = "";
      // An invalid, hidden input must not trap someone on a different view.
      if (v.view === "slice" && (!Number.isFinite(v.level) || v.level <= 0)) v.level = info.level;
      if (v.view === "surface" && !potential && (!Number.isFinite(v.span) || v.span <= 0))
        v.span = Math.max(Math.abs(info.minimum), Math.abs(info.maximum));
      if (!Number.isFinite(v.level) || v.level <= 0 || !Number.isFinite(v.span) || v.span <= 0) {
        viewer?.clear().render();
        this.$refs.fieldSlice.width = 1;
        v.error = "Use positive, finite values for the contour and color scale.";
        return;
      }
      const showSlice = () => {
        slice(this.$refs.fieldSlice, v, 2048);
        plotStamp = stamp(v);
        v.drawn = true;
      };
      if (v.view === "slice") {
        showSlice();
        return;
      }
      const levels = [v.level];
      if (signed(v.kind)) levels.push(-v.level);
      const visible = levels.filter((l) => l > info.minimum && l < info.maximum);
      if (!visible.length) {
        viewer?.clear().render();
        v.error = "Choose an isovalue within the field range, or inspect a slice.";
        return;
      }
      if (!visible.every((l) => complexity(grid, l, info.shape))) {
        viewer?.clear().render();
        v.error = "Surface too complex. Raise the isovalue, use a smaller grid or inspect a slice.";
        return;
      }
      try {
        const lib = await this.loadViewerLib();
        if (
          ticket !== serial ||
          v.view !== "surface" ||
          this.page !== workspace ||
          v.tab !== "field"
        )
          return;
        const host = this.$refs.fieldScene;
        if (!viewer) {
          const probe = document.createElement("canvas");
          const context = probe.getContext("webgl2") || probe.getContext("webgl");
          if (!context) throw new Error("No WebGL");
          context.getExtension("WEBGL_lose_context")?.loseContext();
          viewer = lib.createViewer(host, { backgroundColor: "white", antialias: true });
        }
        viewer.resize();
        const camera = reset ? null : viewer.getView();
        viewer.clear();
        const xyz = [
          info.atoms.length,
          "validated cube",
          ...info.atoms.map((a) => a.join(" ")),
        ].join("\n");
        viewer.addModel(xyz, "xyz");
        viewer.setStyle({}, v.molecule ? { stick: { radius: 0.12 }, sphere: { scale: 0.22 } } : {});
        const vol = volume(lib, info, grid);
        const surface = potential
          ? {
              voldata: volume(lib, info, potential),
              volscheme: new lib.Gradient.RWB(-v.span, v.span),
            }
          : null;
        for (const level of visible) {
          viewer.addIsosurface(vol, {
            isoval: level,
            opacity: v.opacity,
            smoothness: 1,
            ...(surface || { color: level > 0 ? "#087f83" : "#c45426" }),
          });
        }
        viewer.zoomTo();
        // zoomTo restores scale and centering but keeps the previous rotation.
        viewer.setView(camera || [...viewer.getView().slice(0, 4), 0, 0, 0, 1]);
        if (!camera && ["orbital-lab", "bonding"].includes(workspace) && info.atoms.length <= 5) {
          // Small molecules otherwise occupy a tiny fraction of the default scene.
          // Tilt the view so an out-of-plane pair remains visible on a planar input.
          viewer.rotate(55, "x");
          viewer.zoom(1.65);
        }
        viewer.render();
        plotStamp = stamp(v);
        v.drawn = true;
      } catch {
        if (ticket !== serial) return;
        v.view = "slice";
        showSlice();
        v.message = "The 3D renderer was unavailable. Showing a slice of the same field.";
      }
    },
    visualInvalidate() {
      const v = this.visuals;
      serial++;
      chart = spectrumSpec = null;
      v.spectrum = null;
      v.busy = false;
      v.error = v.message = "";
      v.position = null;
      v.locked = false;
    },
    async visualSpectrumFile(input) {
      const file = input.files?.[0],
        v = this.visuals;
      if (!file || v.tab !== "spectrum" || v.busy || v.saving) return;
      input.value = "";
      this.visualInvalidate();
      v.source = spectrumText = "";
      if (!file.size || file.size > mb) {
        v.error = "Choose a text spectrum up to 1 MiB.";
        return;
      }
      const ticket = serial;
      try {
        const text = await file.text();
        if (ticket !== serial) return;
        spectrumText = text;
        v.source = file.name;
        await this.visualPlot();
      } catch {
        if (ticket === serial) v.error = "Cannot read that spectrum.";
      }
    },
    async visualPlot() {
      const v = this.visuals;
      if (!this.desktopMode || this.staticMode || v.busy || v.saving || !spectrumText) return;
      this.visualInvalidate();
      const ticket = serial,
        spec = spectrumRequest(v);
      v.busy = true;
      try {
        const data = await this.api("POST", "/api/visuals/spectrum", spec, {
          quiet: true,
          onFailure: (e) => {
            if (serial === ticket) v.error = e.error;
          },
        });
        if (serial !== ticket) return;
        if (!data?.image) {
          v.error ||= "Could not draw this spectrum. Check the local connection.";
          return;
        }
        chart = data.data;
        spectrumSpec = spec;
        const points = chart.trace.length ? chart.trace : chart.lines;
        const strongest = points.reduce((best, p, i) => (p[1] > points[best][1] ? i : best), 0);
        v.spectrum = {
          image: data.image,
          approval: data.approval,
          count: chart.lines.length,
          unit: chart.unit,
          positions: points.length,
        };
        this.visualCursor(strongest);
      } finally {
        if (serial === ticket) v.busy = false;
      }
    },
    visualCursor(index) {
      if (!chart) return;
      const rows = chart.trace.length ? chart.trace : chart.lines;
      const i = Math.min(rows.length - 1, Math.max(0, Number(index)));
      const [a, b] = chart.limits,
        [lo, hi] = chart.inset,
        [x, y] = rows[i];
      this.visuals.position = { x, y, index: i, pct: 100 * (lo + ((x - a) / (b - a)) * (hi - lo)) };
    },
    visualProbe(e, click = false) {
      const v = this.visuals;
      if (!chart || (v.locked && !click)) return;
      const box = e.currentTarget.getBoundingClientRect();
      const [lo, hi] = chart.inset,
        [a, b] = chart.limits;
      const x = a + (((e.clientX - box.left) / box.width - lo) / (hi - lo)) * (b - a);
      this.visualCursor(nearest(chart.trace.length ? chart.trace : chart.lines, x));
      if (click) v.locked = !v.locked;
    },
    async visualSave() {
      const v = this.visuals;
      if (!this.desktopMode || this.staticMode || v.busy || v.saving) return;
      if (v.tab === "field" && (!v.drawn || stamp(v) !== plotStamp)) return;
      if (v.tab === "spectrum" && (!v.spectrum || !spectrumSpec)) return;
      const folder = v.folder.trim() || "~";
      if (!window.confirm("Save this view and source notes in a new folder inside " + folder + "?"))
        return;
      v.error = v.message = "";
      v.saving = true;
      try {
        const details =
          v.tab === "field" ? capture(v) : { spec: spectrumSpec, approval: v.spectrum.approval };
        const result = await this.api(
          "POST",
          "/api/visuals/" + v.tab + "/export",
          { ...details, folder, confirm: true },
          {
            quiet: true,
            onFailure: (e) => {
              v.error = e.error;
            },
          },
        );
        if (result?.path) v.message = "Saved " + result.files.length + " files in " + result.path;
        else v.error ||= "No confirmation received. Check the destination before retrying.";
      } catch {
        v.error = "Could not capture the figure. Check the view and destination.";
      } finally {
        v.saving = false;
      }
    },
  };
}
