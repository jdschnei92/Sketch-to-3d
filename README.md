# Sketch to Cast

Phone-friendly web app that turns a photo of a hand drawing into a 3D-printable relief, made as a master for pewter casting (or for printing directly).

- Photo in, paper straightened and shadows removed in the browser
- Outline becomes the piece; inner lines are cut in as grooves or raised as ridges
- Sculpted style: smooth balloon-like forms, folds from shading, optional on-device AI depth for layering, squashed from coin-flat to half relief
- Double-sided (mirrored) option, through-holes, casting draft, shrinkage scale-up
- Exports STL, OBJ or 3MF, as one piece or two flat halves
- Installs to the home screen and works offline

Everything runs on the device; no server or account.

## Develop

```
npm install
npx vite        # dev server
npx vite build  # static site in dist/
```

Pushing to `main` deploys to GitHub Pages via `.github/workflows/pages.yml`.
