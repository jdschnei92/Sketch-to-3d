// A built-in sample: a pen drawing of a fish, photographed slightly unevenly lit.
export function sampleCanvas(): HTMLCanvasElement {
  const W = 1400, H = 1050;
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const g = c.getContext('2d')!;
  // table
  g.fillStyle = '#6b5a4a';
  g.fillRect(0, 0, W, H);
  // paper, slightly rotated, with a lighting gradient
  g.save();
  g.translate(W / 2, H / 2);
  g.rotate(-0.04);
  const pw = 1150, ph = 860;
  const grd = g.createLinearGradient(-pw / 2, -ph / 2, pw / 2, ph / 2);
  grd.addColorStop(0, '#fbfaf6');
  grd.addColorStop(1, '#cfccc4');
  g.fillStyle = grd;
  g.fillRect(-pw / 2, -ph / 2, pw, ph);
  g.strokeStyle = '#1b1d22';
  g.lineCap = 'round';
  g.lineJoin = 'round';
  g.lineWidth = 9;
  // body + tail outline (closed)
  g.beginPath();
  g.moveTo(-330, 0);
  g.bezierCurveTo(-250, -210, 120, -230, 230, -40);
  g.lineTo(390, -170);
  g.bezierCurveTo(360, -60, 360, 60, 390, 170);
  g.lineTo(230, 40);
  g.bezierCurveTo(120, 230, -250, 210, -330, 0);
  g.closePath();
  g.stroke();
  // top fin (closed, attached)
  g.beginPath();
  g.moveTo(-90, -160);
  g.bezierCurveTo(-40, -290, 90, -280, 120, -150);
  g.stroke();
  g.lineWidth = 7;
  // gill
  g.beginPath();
  g.moveTo(-170, -120);
  g.bezierCurveTo(-120, -40, -120, 40, -170, 120);
  g.stroke();
  // eye (closed circle for a hole demo)
  g.beginPath();
  g.arc(-245, -35, 30, 0, Math.PI * 2);
  g.stroke();
  // scales
  for (let row = -1; row <= 1; row++)
    for (let k = 0; k < 4; k++) {
      const x = -80 + k * 70 + (row & 1) * 35,
        y = row * 60;
      g.beginPath();
      g.arc(x, y, 30, -Math.PI / 2.2, Math.PI / 2.2);
      g.stroke();
    }
  // tail lines
  for (const yy of [-70, 0, 70]) {
    g.beginPath();
    g.moveTo(275, yy * 0.4);
    g.lineTo(355, yy * 1.4);
    g.stroke();
  }
  g.restore();
  // soft shadow across one corner
  const sh = g.createRadialGradient(W * 0.95, H * 0.95, 50, W * 0.95, H * 0.95, 700);
  sh.addColorStop(0, 'rgba(0,0,0,0.35)');
  sh.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = sh;
  g.fillRect(0, 0, W, H);
  return c;
}
