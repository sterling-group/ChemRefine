# Desktop sessions

**Sessions** keeps an editable local copy of the science you are working on. For a permanent record, [archive a completed run](desktop-studies.md) or [export a report](publication.md).

## Save and recover

1. Build a structure and pin a distance or torsion. Visit **Sessions**, name the study, and choose **Save session**.
2. Change the geometry. Save again or turn on **Automatic recovery** and allow a short pause after the edit. Return to **Sessions** to check the timestamp. Use **Save as copy** to keep two independent versions.
3. Reopen the desktop. Follow **View saves** on Home. **Restore** replaces your current drafts after confirmation. A saved execution page returns to Home. **Previous save** recovers the preceding draft as a separate working copy.
4. Choose **Delete** to remove the saved record and its preceding version. Deleting a save leaves exports, projects and active in-memory data alone.

Automatic recovery starts off. With it on, a change schedules a save after 1.1 seconds. A crash can lose newer edits. Each draft keeps one prior version, and concurrent windows must resolve a changed save by saving a copy. A checksum detects incomplete data. Lists show up to 100 recent records per type. Automatic recovery also retains completed results from the [electronic structure workspace](electronic-workspace.md). Closing the application interrupts active local calculations. Reopening a session does not resubmit any job.

## What stays local

The draft includes the 3D graph and coordination layout, pinned measurements, molecular frames, study parameters, path inputs, network editor, Catalyst and Orbital lab settings, lesson progress, publication text and captured panels. Reopen imported field grids, method templates and external spectra from their sources. Graphs and coordination annotations are inspected again. Confirm atom order before interpreting measurements. On Molecules, XYZ contacts are opt-in distance guides. A supplied bond table takes precedence.

Generated workflow YAML is optional. Finish raw edits first. Only enable this for a workflow free of credentials. The recovered configuration is an unsaved working copy. Check its input folder, templates and relative paths before running it. Without this option, restoring a session leaves the existing workflow editor alone.

The desktop keeps these files under the user state folder in `desktop-records-v1`. The files use account permissions without additional encryption. A record must fit in 48 MiB including image encoding. Reduce the panel count or keep a separate project archive for large studies. Connection settings, job handles with launch authority and active engine processes are outside the draft. Disabling recovery keeps existing local records.

## Repeat the desktop walkthrough

Developers can use the optional `scripts/desktop_matrix.py` harness on a development installation with Node, the Playwright Node package and its Chromium browser. Use a fresh output directory. Run the second pass in the same environment as the first so fonts and screen scaling match.

```sh
python scripts/desktop_matrix.py /tmp/desktop-before
python scripts/desktop_matrix.py /tmp/desktop-after --baseline /tmp/desktop-before
```

The harness opens an isolated local desktop, captures the navigation destinations in both themes at three widths, counts rendered workflow previews and times a 1,200-atom canvas. It exports a report from the recorded example, saves two incomplete path drafts and checks recovery in a fresh desktop session. It rejects external browser connections and submits no chemical calculations. Screenshot comparison flags pages where more than 1% of pixels change by over 24 luminance levels. Inspect flagged images manually, especially when local system information or build numbers change.
