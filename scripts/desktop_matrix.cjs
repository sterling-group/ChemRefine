// Offline Chromium acceptance checks for a fresh ChemRefine profile.
const fs = require("node:fs"),
  path = require("node:path"),
  assert = require("node:assert/strict");
const { chromium } = require("playwright");
const url = fs.readFileSync(0, "utf8").trim(),
  base = new URL(url).origin;
const [folder, phase] = process.argv.slice(2);
let stage = "start";
async function main() {
  const browser = await chromium.launch({
    executablePath: process.env.CHEMREFINE_BROWSER_PATH || undefined,
  });
  const page = await browser.newPage({
    viewport: { width: 1499, height: 900 },
    deviceScaleFactor: 1,
    colorScheme: "dark",
  });
  const errors = [];
  const ui = (fn, ...args) =>
    page.evaluate(
      ({ fn, args }) =>
        Function(
          "ui",
          "params",
          "return (" + fn + ")(ui,...params)",
        )(Alpine.$data(document.body), args),
      { fn: fn.toString(), args },
    );
  const wait = async (fn) =>
    page.waitForFunction(
      (source) =>
        window.Alpine && Function("ui", "return (" + source + ")(ui)")(Alpine.$data(document.body)),
      fn.toString(),
    );
  page.on("pageerror", (e) => errors.push(e.name));
  page.on("dialog", (dialog) => dialog.accept());
  page.on("response", (r) => {
    if (r.status() >= 400) errors.push([new URL(r.url()).pathname, r.status()]);
  });
  await page.route("**/*", (route) => {
    const u = new URL(route.request().url());
    if (u.origin !== base || u.pathname.endsWith("/run") || u.pathname.endsWith("/launch")) {
      errors.push("Unexpected remote or execution request");
      return route.abort();
    }
    return route.continue();
  });
  try {
    const start = Date.now();
    await page.goto(url);
    await wait((b) => b.ready && b.desk.ready && !b.ms.loading && b.library.rows.length > 0);
    console.log("Ready in ms", Date.now() - start);
    if (phase === "recover") {
      await ui((b) => b.showPage("sessions"));
      await ui((b) => b.deskLoad(b.desk.drafts.find((r) => r.name === "Round trip")));
      await wait((b) => b.way.tab === "mode" && b.way.text === "incomplete" && b.way.changed);
      await ui((b) => b.pathTab("irc"));
      assert.equal(await ui((b) => b.way.targets), "unsaved reference");
      assert.equal(await ui((b) => b.pub.spec.panels.length), 2);
      assert.equal(await ui((b) => b.way.status.state), "idle");
      assert.deepEqual(errors, []);
      console.log("Recovered drafts and publication in a new desktop session");
      return;
    }
    const nav = page.locator(".workspace-nav button:visible"),
      titles = await nav.allInnerTexts(),
      results = [];
    for (const theme of ["dark", "light"]) {
      if ((await ui((b) => b.theme)) !== theme)
        await page.getByRole("switch", { name: "Dark mode" }).click();
      await wait((b) => !b.themeSaving);
      assert.equal(await ui((b) => b.theme), theme);
      for (const [index, title] of titles.entries()) {
        stage = theme + " " + title;
        await page.setViewportSize({ width: 1499, height: 900 });
        await nav.nth(index).click();
        await page.waitForTimeout(310);
        if (title === "Workflow library") {
          const metrics = await ui((b) => {
            const start = performance.now(),
              ctx = b.$refs.seed.getContext("2d"),
              gradient = ctx.createLinearGradient,
              label = ctx.fillText,
              sphere = ctx.createRadialGradient;
            let atoms = 0,
              sticks = 0,
              views = 0,
              required = 0;
            ctx.fillText=function(text,...args){
              if(text.startsWith("Detail ·"))required+=2;
              return label.call(this,text,...args);
            };
            ctx.createLinearGradient = function (...p) {
              sticks++;
              return gradient.apply(this, p);
            };
            ctx.createRadialGradient = function (...p) {
              atoms++;
              return sphere.apply(this, p);
            };
            try {
              for (const row of b.library.rows) {
                if (!row.xyz) continue;
                const points = b.seedPoints(row.xyz),
                  before = atoms;
                required += points.length;
                b.drawSeed(row.xyz);
                if (atoms > before) views++;
              }
            } finally {
              ctx.fillText=label;
              ctx.createLinearGradient = gradient;
              ctx.createRadialGradient = sphere;
              b.drawSeed(b.library.preview?.xyz || b.library.rows[0].xyz);
            }
            return {
              views,
              required,
              atoms,
              sticks,
              count: b.library.rows.length,
              ms: Math.round(performance.now() - start),
            };
          });
          console.log(theme, metrics);
          assert.equal(metrics.views, metrics.count - 1);
          assert.equal(metrics.atoms, metrics.required);
          assert(metrics.sticks > 0);
        }
        for (const width of [1499, 932, 390]) {
          await page.setViewportSize({ width, height: 900 });
          await page.waitForTimeout(200);
          const state = await page.evaluate(() => ({
            scroll: document.documentElement.scrollWidth,
            clipped: Array.from(document.querySelectorAll("button,h2,h3")).filter(
              (x) =>
                x.offsetWidth &&
                x.scrollWidth > x.clientWidth + 4 &&
                getComputedStyle(x).overflowX !== "visible",
            ).length,
            heap: performance.memory?.usedJSHeapSize,
          }));
          assert(state.scroll <= width + 2, "Unexpected horizontal scroll");
          assert.equal(state.clipped, 0, "Clipped controls");
          const name = theme + "-" + index + "-" + width + ".png";
          await page.screenshot({
            path: path.join(folder, name),
            animations: "disabled",
            scale: "css",
          });
          results.push({ theme, title, width, name, ...state });
        }
      }
      await page.setViewportSize({ width: 1499, height: 900 });
    }
    stage = "H3 report";
    await ui((b) => b.showPage("pathways"));
    await ui((b) => b.pathTab("transfer"));
    assert(Math.abs((await ui((b) => b.way.data.barrier)) - 71.6546) < 0.0001);
    await ui((b) => b.pathPaint(true));
    await ui((b) => b.pathPanel());
    await ui((b) => b.pubCanvas(b.$refs.wayPlot, "Energy profile", "H3 doublet"));
    assert.equal(await ui((b) => b.pub.spec.panels.length), 2);
    stage = "H3 proof";
    await ui((b) => b.pubFromTransfer());
    assert.equal(await ui((b) => b.pub.error), "");
    await wait((b) => !!b.pub.preview);
    stage = "H3 export";
    await ui((b) => b.pubBuild(true));
    assert.equal(await ui((b) => b.pub.error), "");
    await wait((b) => !!b.pub.result);
    assert((await ui((b) => b.pub.result.files)).includes("report.pdf"));
    stage = "large molecule";
    await ui((b) => b.showPage("molecules"));
    const latency = await ui((b) => {
      const f = {
        symbols: Array(1200).fill("C"),
        positions: Array.from({ length: 1200 }, (_, i) => [
          i % 40,
          Math.floor(i / 40),
          Math.sin(i),
        ]),
      };
      const start = performance.now();
      b.drawMolecule("molImage", f, true);
      for (let i = 0; i < 5; i++) b.fitMolecule("molImage", 1.01);
      return (performance.now() - start) / 6;
    });
    console.log("1200 atoms, ms per canvas submission", latency);
    assert(latency < 1000, "Canvas unresponsive");
    stage = "autosave";
    await ui((b) => b.showPage("pathways"));
    await ui((b) => b.pathTab("irc"));
    await ui((b) => {
      b.way.targets = "unsaved reference";
      b.pathDirty();
    });
    await ui((b) => b.pathTab("mode"));
    await ui((b) => {
      b.way.text = "incomplete";
      b.pathDirty();
      b.desk.name = "Round trip";
      return b.deskAuto();
    });
    await wait((b) => !!b.desk.id);
    fs.writeFileSync(path.join(folder, "results.json"), JSON.stringify(results, null, 2));
    console.log(results.length, "visual states captured");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
main().catch((e) => {
  console.error(stage, e.name, e.message.split("\n")[0].replaceAll(url, "[session]").slice(0, 100));
  process.exitCode = 1;
});
