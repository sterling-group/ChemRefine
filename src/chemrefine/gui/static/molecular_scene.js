// Orthographic camera with independent view, hit testing and edits in molecular coordinates.
"use strict";
// biome-ignore lint/correctness/noUnusedVariables: used by the desktop workbench script
function molecularScene(depth = molecularDepth()) {
  const add = (a, b) => a.map((x, i) => x + b[i]);
  const sub = (a, b) => a.map((x, i) => x - b[i]);
  const mul = (a, k) => a.map((x) => x * k);
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const norm = (a) => Math.hypot(...a);
  const normalize = (a) => mul(a, 1 / (norm(a) || 1));
  const cross = ([x, y, z], [a, b, c]) => [y * c - z * b, z * a - x * c, x * b - y * a];
  const axes = () => [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  const colors = {
    Fe: "#d76c36",
    Ru: "#755db7",
    Pd: "#3975ac",
    Co: "#3664ca",
    Ni: "#11936f",
    Cu: "#cf752d",
    Pt: "#7a8baa",
    Mn: "#ad5796",
    Rh: "#9055ae",
    Zn: "#667791",
    Au: "#d59713",
    Ir: "#61579e",
    H: "#e7edf3",
    C: "#46546a",
    N: "#336eee",
    O: "#ec3741",
    F: "#6ac750",
    Cl: "#45b778",
    S: "#ebb027",
    Br: "#af4642",
    I: "#7758b8",
    P: "#f88029",
    B: "#ee9290",
  };
  const rgb = (hex) => [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16));
  const tint = (hex, k) =>
    "rgb(" +
    rgb(hex)
      .map((c) => Math.round(k < 0 ? c * (1 + k) : c + (255 - c) * k))
      .join(",") +
    ")";
  // Find a broad projection, independent of input orientation. Rotation never changes the atoms.
  function orient(positions) {
    if (positions.length < 2) return axes();
    let x = normalize(positions.reduce((a, b) => (norm(a) > norm(b) ? a : b)));
    if (!norm(x)) return axes();
    const covariance = (v) => positions.reduce((s, p) => add(s, mul(p, dot(p, v))), [0, 0, 0]);
    for (let i = 0; i < 10; i++) x = normalize(covariance(x));
    let up = axes().sort((a, b) => Math.abs(dot(a, x)) - Math.abs(dot(b, x)))[0];
    const orth = (v) => sub(v, mul(x, dot(x, v)));
    up = normalize(orth(up));
    for (let i = 0; i < 12; i++) {
      const candidate = orth(covariance(up));
      if (norm(candidate) < 1e-9) break;
      up = normalize(candidate);
    }
    const z = normalize(cross(x, up));
    return norm(z) > 0.9 ? [x, normalize(cross(z, x)), z] : axes();
  }
  let rotation = axes(),
    origin = [0, 0, 0],
    shift = [0, 0],
    size = 65,
    base = 0,
    center = [0, 0],
    zoom = 1;
  let orbitBounds = null,
    markers = [];
  let atoms = [],
    bonds = [],
    stamp = "";
  const rotated = (p) => rotation.map((v) => dot(sub(p, origin), v));
  function spin(dx, dy) {
    const [x, y, z] = rotation;
    const yaw = dx * 0.009,
      pitch = dy * 0.009;
    const a = add(mul(x, Math.cos(yaw)), mul(z, Math.sin(yaw)));
    const b = add(mul(z, Math.cos(yaw)), mul(x, -Math.sin(yaw)));
    const c = add(mul(y, Math.cos(pitch)), mul(b, -Math.sin(pitch)));
    const axis = normalize(cross(a, c));
    rotation = [normalize(a), normalize(cross(axis, a)), axis];
  }
  function fit(graph, angle = true) {
    orbitBounds = null;
    const pos = graph.positions;
    origin = pos.length ? mul(pos.reduce(add, [0, 0, 0]), 1 / pos.length) : [0, 0, 0];
    zoom = 1;
    shift = [0, 0];
    stamp = "";
    if (angle) {
      rotation = orient(pos.map((p) => sub(p, origin)));
      if (pos.length > 2) spin(18, -26);
    }
  }
  function move(x, y, z) {
    return rotation[0].map((k, i) => (x * k - y * rotation[1][i] + z * rotation[2][i]) / size);
  }
  function world(x, y, anchor) {
    return add(origin, move(x - center[0], y - center[1], anchor ? rotated(anchor)[2] * size : 0));
  }
  function hit(x, y) {
    const pin = markers.find((p) => Math.hypot(x - p.x, y - p.y) < 15);
    if (pin) return { site: pin.site, nucleus: pin.nucleus };
    const atom = atoms.find((a) => Math.hypot(a.x - x, a.y - y) <= Math.max(10, a.r + 3));
    if (atom) return { atom: atom.i };
    let min = 12,
      found = null;
    for (const b of bonds) {
      const u = b.a,
        v = b.b;
      const dx = v.x - u.x,
        dy = v.y - u.y;
      const t = ((x - u.x) * dx + (y - u.y) * dy) / (dx * dx + dy * dy || 1);
      if (t <= 0 || t >= 1) continue;
      const gap = Math.hypot(x - u.x - dx * t, y - u.y - dy * t);
      if (gap < min) {
        min = gap;
        found = b.contact ? { contact: b.contact } : { bond: b.i };
      }
    }
    return found || {};
  }
  function paint(canvas, graph, opts, chemistry, preview = null) {
    if (!canvas) return;
    markers = [];
    const box = opts.box || canvas.getBoundingClientRect(),
      w = box.width,
      h = box.height;
    if (!w || !h) return;
    const dpr =
      opts.resolution ||
      Math.min(
        4,
        Math.sqrt(9200000 / (w * h)),
        Math.max(opts.drafting ? 1.5 : 3, window.devicePixelRatio || 1),
      );
    const key = [w, h].join("/");
    if (stamp !== key) {
      base = 0;
      stamp = key;
    }
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (opts.paper) {
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, w, h);
    }
    const metals = opts.metalAtoms || [];
    const coords = graph.positions.map(rotated);
    if (!coords.length) {
      atoms = [];
      bonds = [];
      center = [w / 2, h / 2];
      base = Math.min(w, h) / 6;
      size = base * zoom;
      return;
    }
    // Lock the molecular scale between fits. Placing or dragging a new atom
    // must not move the previous atoms away from their screen locations.
    if (!base) {
      const guide = opts.siteGuides;
      const span = guide ? norm(sub(graph.positions[guide.center], origin)) + 2.55 : 0;
      const extent = Math.max(
        1.55,
        span,
        ...graph.positions.map((p) => norm(sub(p, origin)) + 0.48),
      );
      const maxY = Math.max(
        1.25,
        guide ? Math.abs(coords[guide.center][1]) + 2.45 : 0,
        ...coords.map((p) => Math.abs(p[1]) + 0.55),
      );
      const margin = opts.style === "space" ? 1 : 0;
      const [sx, sy] = orbitBounds || [extent, Math.max(extent * 0.5, maxY)];
      base = Math.min(150, (w - 50) / (2 * (sx + margin)), (h - 54) / (2 * (sy + margin)));
    }
    if (!opts.freezeScale) size = Math.max(1, base) * zoom;
    center = [w / 2 + shift[0], h / 2 + shift[1]];
    const lines = opts.style === "wire";
    const populationScale = Math.max(0.01, ...(opts.spinMap || []).map((x) => Math.abs(x)));
    function spinColor(value) {
      const fraction = Math.min(1, Math.abs(value) / populationScale);
      const hue = value > 0 ? [6, 124, 143] : [204, 77, 24];
      return (
        "#" +
        hue
          .map((channel) =>
            Math.round(220 + (channel - 220) * fraction)
              .toString(16)
              .padStart(2, "0"),
          )
          .join("")
      );
    }
    const all = coords.map(([x, y, z], i) => {
      const element = graph.symbols[i];
      const props = chemistry.elements[element];
      const cov = props?.[1] || 0.72;
      const color = opts.spinMap?.length
        ? spinColor(opts.spinMap[i])
        : colors[element] || props?.[2] || "#93acc0";
      const r =
        opts.style === "space"
          ? element === "H"
            ? 0.94
            : Math.min(1.65, 1 + cov * 0.53)
          : lines
            ? 0.054
            : 0.134 + Math.min(1.45, cov) * 0.275;
      return {
        i,
        element,
        color,
        x: center[0] + size * x,
        y: center[1] - size * y,
        z,
        r: Math.max(2, size * (metals.includes(i) ? Math.max(r, 0.49) : r)),
      };
    });
    const allH = !all.some((b) => b.element !== "H");
    const visible = (a) =>
      opts.shellOnly
        ? a.footprint || metals.includes(a.i) || opts.donorAtoms.includes(a.i)
        : opts.hydrogens ||
          a.element !== "H" ||
          allH ||
          opts.selection.includes(a.i) ||
          opts.donorAtoms?.includes(a.i) ||
          opts.annotations?.some((p) => p.ids.includes(a.i));
    atoms = all.filter(visible).sort((a, b) => b.z - a.z);
    bonds = [];
    const layers = atoms.map((a) => ({ z: a.z, a }));
    const sel = opts.selection;
    // Centroids exist only in this projection. They cannot be picked as nuclei,
    // counted in the formula or included in an exported coordinate file.
    const edges = [...graph.bonds, ...(graph.dative || []).map(([i, j]) => [i, j, 1])];
    const faces = new Map();
    for (const face of graph.haptic || []) {
      const xyz = mul(face.atoms.map((i) => graph.positions[i]).reduce(add), 1 / face.atoms.length);
      const [x, y, z] = rotated(xyz);
      const centroid = {
        i: all.length,
        x: center[0] + size * x,
        y: center[1] - size * y,
        z,
        r: 4,
        footprint: face,
      };
      faces.set(face.metal + "/" + face.atoms[0], centroid);
      if (opts.style !== "space") {
        all.push(centroid);
        edges.push([centroid.i, face.metal, 1]);
        ctx.save();
        for (const [i, j] of graph.bonds) {
          if (!face.atoms.includes(i) || !face.atoms.includes(j)) continue;
          ctx.beginPath();
          ctx.moveTo(centroid.x, centroid.y);
          ctx.lineTo(all[i].x, all[i].y);
          ctx.lineTo(all[j].x, all[j].y);
          ctx.closePath();
          ctx.fillStyle = "#8a54d02c";
          ctx.fill();
        }
        for (const i of face.atoms) {
          ctx.beginPath();
          ctx.moveTo(centroid.x, centroid.y);
          ctx.lineTo(all[i].x, all[i].y);
          ctx.strokeStyle = "#8352baac";
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(centroid.x, centroid.y, 4, 0, Math.PI * 2);
        ctx.fillStyle = "#7e46b1";
        ctx.fill();
        ctx.restore();
      }
    }
    const coord = (idx) => idx >= graph.bonds.length;
    const contactColor = (idx) =>
      all[edges[idx][0]].footprint
        ? "#8a55bc"
        : opts.bridgeAtoms?.includes(edges[idx][0])
          ? "#d47623"
          : "#16978a";
    const allGuides = opts.siteGuides ? [opts.siteGuides, ...(opts.peerGuides || [])] : [];
    for (const guides of allGuides) {
      const pivot = all[guides.center];
      const points = guides.layout.vectors.map((vector, site) => {
        const [x, y, z] = rotation.map((axis) => dot(vector, axis) * size * 2.12);
        return { site, x: pivot.x + x, y: pivot.y - y, z };
      });
      const anchors = all.slice();
      for (const id of guides.layout.occupied) {
        const virtual = faces.get(guides.center + "/" + id);
        if (virtual) anchors[id] = virtual;
      }
      const badges = coordinationGuides(ctx, guides, points, pivot, anchors, w, h, atoms);
      for (const marker of badges)
        markers.push({
          ...marker,
          nucleus: guides.nucleus,
          prefix: allGuides.length > 1 ? String(guides.nucleus + 1) : "",
        });
    }
    if (opts.style !== "space")
      edges.forEach(([i, j, order], idx) => {
        const a = all[i],
          b = all[j];
        if (!a || !b || !visible(a) || !visible(b)) return;
        if (!a.footprint) bonds.push({ a, b, i: idx, contact: coord(idx) ? [i, j] : null });
        const gap = order === 3 ? 0.16 : 0.19;
        const offsets = order === 3 ? [-gap, 0, gap] : order === 1 ? [0] : [-gap / 2, gap / 2];
        for (const offset of offsets) {
          const dashed =
            coord(idx) || graph.connectivity === "inferred" || (order === 1.5 && offset > 0);
          for (const side of [0, 1]) {
            const u = side ? b : a,
              v = side ? a : b;
            const depth = Math.min(u.z, (u.z + v.z) / 2) - 0.001;
            layers.push({
              z: depth,
              stick: { u, v, offset: offset * (side ? -1 : 1), dashed, order, idx },
            });
          }
        }
      });
    const selected = opts.bond;
    function stick({ u, v, offset, dashed, order, idx }) {
      const dx = v.x - u.x,
        dy = v.y - u.y;
      const len = Math.hypot(dx, dy);
      if (len < 1) return;
      const radius = Math.max(
        lines ? 1.2 : 1.65,
        size * (lines ? 0.023 : order === 1 ? 0.082 : order === 3 ? 0.047 : 0.056),
      );
      ctx.save();
      ctx.translate(u.x, u.y);
      ctx.rotate(Math.atan2(dy, dx));
      ctx.translate(0, offset * size);
      if (idx === selected) {
        ctx.fillStyle = "#12aaa9";
        ctx.fillRect(0, -radius - 3, len / 2 + 1, radius * 2 + 6);
      }
      const color = coord(idx) ? contactColor(idx) : u.element === "H" ? "#b3c1d2" : u.color;
      const shade = ctx.createLinearGradient(0, -radius, 0, radius);
      for (const [at, k] of [
        [0, -0.3],
        [0.2, 0.05],
        [0.38, 0.46],
        [0.58, 0.04],
        [1, -0.52],
      ])
        shade.addColorStop(at, tint(color, k));
      ctx.lineCap = "butt";
      ctx.lineWidth = radius * 2;
      ctx.strokeStyle = shade;
      if (dashed) ctx.setLineDash([radius * 1.65, radius * 1.1]);
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(len / 2 + 0.45, 0);
      ctx.stroke();
      ctx.restore();
    }
    function ball(a) {
      const { x, y, r, color } = a;
      const marked = sel.includes(a.i);
      if (marked || opts.hover === a.i) {
        ctx.beginPath();
        ctx.arc(x, y, r + 5, 0, 2 * Math.PI);
        ctx.strokeStyle = marked ? "#087f83" : "#9bb6c5";
        ctx.lineWidth = marked ? 2.8 : 1.6;
        ctx.stroke();
      }
      const light = ctx.createRadialGradient(
        x - r * 0.3,
        y - r * 0.39,
        0,
        x - r * 0.12,
        y - r * 0.19,
        r * 1.14,
      );
      const stops =
        a.element === "H"
          ? [
              [0, 0.98],
              [0.29, 0.55],
              [0.67, -0.03],
              [0.88, -0.19],
              [1, -0.33],
            ]
          : [
              [0, 0.67],
              [0.09, 0.39],
              [0.29, 0.09],
              [0.65, -0.11],
              [0.87, -0.48],
              [1, -0.24],
            ];
      for (const [t, k] of stops) light.addColorStop(t, tint(color, k));
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = light;
      ctx.fill();
      ctx.lineWidth = 0.65;
      ctx.strokeStyle = tint(color, -0.28);
      ctx.stroke();
    }
    const items = [];
    const normal = (c) => rgb(c).map((channel) => channel / 255);
    for (const a of atoms) {
      const p = [a.x, a.y, a.z * size],
        c = normal(a.color);
      items.push(...p, ...p, ...c, ...c, a.r, 0, 0);
    }
    // Each pair of bicolour half-bonds becomes one depth-tested cylinder.
    for (const obj of layers) {
      if (!obj.stick) continue;
      const { u, v, idx, offset, dashed, order } = obj.stick;
      if (edges[idx][0] !== u.i) continue;
      const dx = v.x - u.x,
        dy = v.y - u.y;
      const move = (offset * size) / (Math.hypot(dx, dy) || 1);
      const p = (a) => [a.x - dy * move, a.y + dx * move, a.z * size];
      const color = (a) =>
        normal(
          coord(idx)
            ? contactColor(idx)
            : idx === selected
              ? "#00b4a8"
              : a.element === "H"
                ? "#b3c1d2"
                : a.color,
        );
      const rad = Math.max(
        1.5,
        size * (lines ? 0.027 : order === 1 ? 0.088 : order === 3 ? 0.047 : 0.057),
      );
      items.push(
        ...p(u),
        ...p(v),
        ...color(u),
        ...color(v),
        rad + (idx === selected ? 1.8 : 0),
        dashed ? rad * 3.15 : 0,
        0,
      );
    }
    if (!depth(ctx, w, h, dpr, items)) {
      for (const obj of layers.sort((a, b) => a.z - b.z)) {
        if (obj.a) ball(obj.a);
        else stick(obj.stick);
      }
    }
    for (const a of atoms) {
      const added =
        opts.newAtoms?.includes(a.i) || (opts.highlight?.includes(a.i) && a.element !== "H");
      const active = opts.tool === "catalyst" && metals.length > 1 && a.i === opts.centerAtom;
      if (!active && !added && !sel.includes(a.i) && opts.hover !== a.i) continue;
      ctx.beginPath();
      ctx.arc(a.x, a.y, a.r + 5, 0, 2 * Math.PI);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = added
        ? "#e58c24"
        : active
          ? "#17557c"
          : sel.includes(a.i)
            ? "#038277"
            : "#75a0bd";
      ctx.stroke();
    }
    if (preview) {
      ctx.save();
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#087f83";
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(all[preview.from].x, all[preview.from].y);
      ctx.lineTo(preview.x, preview.y);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(preview.x, preview.y, 10, 0, Math.PI * 2);
      ctx.fillStyle = "#0d9488";
      ctx.fill();
      ctx.restore();
    }
    for (const a of [...atoms].reverse()) {
      const q = graph.charges[a.i];
      if (!opts.labels && !sel.includes(a.i) && !q && !metals.includes(a.i)) continue;
      const text =
        (graph.isotopes[a.i] || "") +
        a.element +
        ((metals.includes(a.i) || q) && !opts.labels && !sel.includes(a.i) ? "" : a.i + 1) +
        (q ? (Math.abs(q) === 1 ? "" : "⁰¹²³⁴⁵⁶⁷⁸⁹"[Math.abs(q)]) + (q > 0 ? "⁺" : "⁻") : "");
      ctx.font = "600 12px system-ui";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineJoin = "round";
      ctx.lineWidth = 3;
      ctx.strokeStyle = "white";
      ctx.strokeText(text, a.x, a.y);
      ctx.fillStyle = "#153e52";
      ctx.fillText(text, a.x, a.y);
      if (metals.length > 1 && metals.includes(a.i) && !opts.labels) {
        const marker = "M" + (metals.indexOf(a.i) + 1);
        ctx.font = "bold 10px system-ui";
        ctx.strokeText(marker, a.x, a.y + 13);
        ctx.fillText(marker, a.x, a.y + 13);
      }
    }
    if (opts.couplings?.length) exchangeOverlay(ctx, all, opts.couplings, opts.activePair, w, h);
    if (markers.length) coordinationBadges(ctx, markers);
    if (opts.annotations?.length) measurementOverlay(ctx, all, w, h, opts.annotations);
    if (opts.axes) {
      const ox = 36,
        oy = h - 36;
      ctx.save();
      ctx.font = "bold 10px system-ui";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineWidth = 1.8;
      for (const i of [0, 1, 2].sort((i, j) => rotation[2][i] - rotation[2][j])) {
        const dx = rotation[0][i],
          dy = -rotation[1][i];
        ctx.strokeStyle = ctx.fillStyle = ["#c84337", "#007265", "#336ad1"][i];
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(ox + 20 * dx, oy + 20 * dy);
        ctx.stroke();
        ctx.fillText("XYZ"[i], ox + 28 * dx, oy + 28 * dy);
      }
      ctx.restore();
    }
  }
  return {
    fit,
    spin,
    paint,
    coordination(graph, reset = true, shell = false) {
      fit(graph, false);
      if (reset) {
        rotation = axes();
        spin(49, -56);
      }
      const metalSet = [
        ...new Set([
          ...(graph.dative || []).map((v) => v[1]),
          ...(graph.haptic || []).map((f) => f.metal),
        ]),
      ];
      if (!metalSet.length) return;
      const donors = [
        ...new Set([
          ...(graph.dative || []).map((v) => v[0]),
          ...(graph.haptic || []).flatMap((f) => f.atoms),
        ]),
      ];
      const key = [...metalSet, ...donors];
      const positions = graph.positions;
      if (shell) {
        origin = mul(metalSet.map((i) => positions[i]).reduce(add), 1 / metalSet.length);
        const extent =
          Math.max(
            ...metalSet.map((i) => norm(sub(positions[i], origin)) + 2.12),
            ...key.map((i) => norm(sub(positions[i], origin))),
          ) + 0.58;
        orbitBounds = [extent, extent];
        return;
      }
      if (!reset) return;
      // Score views only. Prefer a clear metal centre and unobstructed donors,
      // then rotate the camera in its plane to fill the available width.
      const rel = positions.map((p) => sub(p, origin));
      const others = graph.symbols.flatMap((s, i) => (s === "H" || key.includes(i) ? [] : [i]));
      let best = Infinity,
        preferred = rotation;
      for (let i = 0; i < 84; i++) {
        const z = 1 - (2 * i + 1) / 84,
          r = Math.sqrt(1 - z * z),
          phi = i * 2.39996323;
        const look = [r * Math.cos(phi), r * Math.sin(phi), z];
        const u = normalize(cross([0, 0, 1], look)),
          v = cross(look, u);
        const projected = rel.map((p) => [dot(p, u), dot(p, v)]);
        let cost = 0;
        for (const f of graph.haptic || []) {
          // Oblique views separate face and metal while keeping the ring legible.
          const axial = normalize(
            sub(
              mul(f.atoms.map((i) => positions[i]).reduce(add), 1 / f.atoms.length),
              positions[f.metal],
            ),
          );
          cost += 22 * (Math.abs(dot(axial, look)) - 0.43) ** 2;
        }
        for (let q = 0; q < key.length; q++) {
          const a = projected[key[q]];
          const gap = (j) => Math.hypot(a[0] - projected[j][0], a[1] - projected[j][1]);
          for (let j = q + 1; j < key.length; j++) cost += 20 * Math.max(0, 1.3 - gap(key[j])) ** 2;
          for (const j of others)
            cost += (q < metalSet.length ? 12 : 3) * Math.max(0, 0.82 - gap(j)) ** 2;
        }
        for (let tilt = 0; tilt < 6; tilt++) {
          const t = (tilt * Math.PI) / 6,
            cos = Math.cos(t),
            sin = Math.sin(t);
          const score = cost + Math.max(...projected.map((p) => Math.abs(p[1] * cos - p[0] * sin)));
          if (score < best) {
            const x = add(mul(u, cos), mul(v, sin));
            preferred = [x, cross(look, x), look];
            best = score;
          }
        }
      }
      rotation = preferred;
    },
    align(graph, plane) {
      fit(graph, false);
      const [x, y, z] = axes();
      rotation = plane === "xz" ? [x, z, mul(y, -1)] : plane === "yz" ? [y, z, x] : axes();
    },
    track(graph, ids, frames) {
      // Keep a common scale across a full turn and all relaxed geometries.
      const [a, b, c] = ids.map((i) => graph.positions[i]);
      const x = normalize(sub(c, b)),
        z = normalize(cross(x, sub(a, b)));
      if (norm(z) < 0.9) return;
      fit(graph, false);
      rotation = [x, cross(z, x), z];
      origin = mul(add(b, c), 0.5);
      let left = 0,
        right = 0,
        r = 0;
      for (const xyz of [graph.positions, ...frames]) {
        for (const p of xyz) {
          const [u, v, w] = rotated(p);
          left = Math.min(left, u);
          right = Math.max(right, u);
          r = Math.max(r, Math.hypot(v, w));
        }
      }
      origin = add(origin, mul(x, (left + right) * 0.5));
      orbitBounds = [(right - left) * 0.5 + 0.58, r + 0.42];
      spin(0, -44);
    },
    world,
    hit,
    move,
    pan(dx, dy) {
      shift = add(shift, [dx, dy]);
    },
    zoom(f) {
      zoom = Math.min(5, Math.max(0.4, zoom * f));
    },
    get atoms() {
      return atoms;
    },
    get distance() {
      return size;
    },
  };
}
