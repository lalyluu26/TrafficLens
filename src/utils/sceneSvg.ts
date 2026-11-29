// Original procedural illustrations preserved. Never interpolates user HTML.
function tree(x: number, y: number, r: number) {
  return (
    '<ellipse cx="' +
    (x + 4) +
    '" cy="' +
    (y + 5) +
    '" rx="' +
    (r + 2) +
    '" ry="' +
    r +
    '" fill="#53695a" opacity=".17"/><circle cx="' +
    x +
    '" cy="' +
    y +
    '" r="' +
    r +
    '" fill="#6e9277"/><circle cx="' +
    (x - 4) +
    '" cy="' +
    (y - 4) +
    '" r="' +
    r * 0.69 +
    '" fill="#85a488"/>'
  );
}
function car(x: number, y: number, color: string, angle: number, bus: boolean) {
  var w = bus ? 24 : 21,
    h = bus ? 59 : 36;
  return (
    '<g transform="translate(' +
    x +
    " " +
    y +
    ") rotate(" +
    angle +
    ')"><rect x="-9" y="' +
    (-h / 2 + 3) +
    '" width="' +
    w +
    '" height="' +
    h +
    '" rx="4" fill="#182b29" opacity=".22"/><rect x="' +
    -w / 2 +
    '" y="' +
    -h / 2 +
    '" width="' +
    w +
    '" height="' +
    h +
    '" rx="4" fill="' +
    color +
    '"/><rect x="' +
    (-w / 2 + 3) +
    '" y="' +
    (-h / 2 + 7) +
    '" width="' +
    (w - 6) +
    '" height="' +
    (bus ? 35 : 14) +
    '" rx="2" fill="#5a7478"/><path d="M' +
    (-w / 2 + 3) +
    " " +
    (-h / 2 + 11) +
    "h" +
    (w - 6) +
    '" stroke="#8ba3a3" stroke-width="1"/><rect x="' +
    (-w / 2 + 4) +
    '" y="' +
    (h / 2 - 7) +
    '" width="' +
    (w - 8) +
    '" height="3" rx="1" fill="#709190"/><path d="M' +
    (-w / 2 + 2) +
    " " +
    (-h / 2 + 3) +
    "h4m" +
    (w - 8) +
    ' 0h4" stroke="#f4e8b4" stroke-width="2"/></g>'
  );
}
function truck(x: number, y: number, angle: number) {
  return (
    '<g transform="translate(' +
    x +
    " " +
    y +
    ") rotate(" +
    angle +
    ')"><rect x="-12" y="-24" width="29" height="60" rx="3" fill="#19352b" opacity=".2"/><rect x="-13" y="-28" width="26" height="45" rx="2" fill="#f5f4e8" stroke="#9faea3" stroke-width="1"/><path d="M-10-22h20M-10-16h20M-10-10h20M-10-4h20M-10 2h20M-10 8h20" stroke="#dbe0d7" stroke-width="1"/><rect x="-12" y="18" width="24" height="14" rx="3" fill="#dce7dd"/><rect x="-9" y="22" width="18" height="6" rx="1" fill="#5d7980"/></g>'
  );
}
function building(x: number, y: number, w: number, h: number, c: string) {
  return (
    '<rect x="' +
    (x + 7) +
    '" y="' +
    (y + 7) +
    '" width="' +
    w +
    '" height="' +
    h +
    '" rx="3" fill="#6d8175" opacity=".16"/><rect x="' +
    x +
    '" y="' +
    y +
    '" width="' +
    w +
    '" height="' +
    h +
    '" rx="3" fill="' +
    c +
    '" stroke="#a5b4aa" stroke-width="2"/><rect x="' +
    (x + 7) +
    '" y="' +
    (y + 7) +
    '" width="' +
    (w - 14) +
    '" height="' +
    (h - 14) +
    '" rx="2" fill="none" stroke="#c5cfc4" stroke-width="2"/><rect x="' +
    (x + w - 31) +
    '" y="' +
    (y + 13) +
    '" width="17" height="14" fill="#9caaa2"/><path d="M' +
    (x + 14) +
    " " +
    (y + 12) +
    "v" +
    (h - 24) +
    "M" +
    (x + 22) +
    " " +
    (y + 12) +
    "v" +
    (h - 24) +
    '" stroke="#c8d1c6" stroke-width="2"/>'
  );
}
function cross(x: number, y: number, vertical: boolean) {
  var s = "";
  for (var i = 0; i < 6; i++) {
    s +=
      '<rect x="' +
      (x + (vertical ? 0 : i * 13)) +
      '" y="' +
      (y + (vertical ? i * 13 : 0)) +
      '" width="' +
      (vertical ? 28 : 8) +
      '" height="' +
      (vertical ? 8 : 28) +
      '" rx=".8" fill="#edf0df" opacity=".9"/>';
  }
  return s;
}
export function sceneSvg(scene: number = 0, t: number = 0) {
  scene = ((Math.floor(Number(scene) || 0) % 3) + 3) % 3;
  t = Number(t) || 0;
  var shift = Math.round((t % 18) * 2),
    s =
      '<svg viewBox="0 0 800 450" role="img" aria-label="Phác họa cảnh giao thông từ camera giả lập" xmlns="http://www.w3.org/2000/svg"><rect width="800" height="450" fill="#d5ded0"/>';
  if (scene === 0) {
    s +=
      '<rect x="0" y="138" width="800" height="181" fill="#bdc7be"/><rect x="303" y="0" width="182" height="450" fill="#bdc7be"/><rect x="0" y="150" width="800" height="157" fill="#657478"/><rect x="315" y="0" width="158" height="450" fill="#657478"/><path d="M0 153h312M477 153h323M0 304h312M477 304h323M318 0v147M470 0v147M318 310v140M470 310v140" stroke="#eceddb" stroke-width="2"/><path d="M0 228h280M509 228h291M393 0v110M393 344v106" stroke="#d3c88c" stroke-width="2" stroke-dasharray="18 14"/><path d="M0 191h272M515 191h285M0 267h272M515 267h285M354 0v110M434 0v110M354 344v106M434 344v106" stroke="#c9d1c5" stroke-width="2" stroke-dasharray="16 17"/>';
    s +=
      cross(315, 113, false) +
      cross(315, 313, false) +
      cross(276, 153, true) +
      cross(485, 153, true) +
      cross(276, 231, true) +
      cross(485, 231, true);
    s +=
      building(38, 20, 135, 88, "#b9c7be") +
      building(180, 24, 92, 72, "#c0cabe") +
      building(531, 28, 134, 70, "#bcc9c1") +
      building(36, 354, 130, 80, "#bcc7bd") +
      building(590, 350, 164, 86, "#bac7bc");
    [
      [25, 115, 13],
      [192, 115, 15],
      [277, 36, 13],
      [281, 103, 10],
      [520, 116, 13],
      [713, 42, 19],
      [752, 93, 20],
      [545, 365, 14],
      [520, 426, 17],
      [250, 362, 18],
      [213, 410, 16],
      [776, 335, 15],
    ].forEach(function (a) {
      s += tree(a[0], a[1], a[2]);
    });
    s +=
      '<path d="M285 125h15v15M488 128h15v15M295 324h10v12M487 324h12v12" fill="none" stroke="#52665a" stroke-width="3"/><rect x="282" y="121" width="7" height="14" rx="2" fill="#3f5149"/><circle cx="285.5" cy="125" r="1.5" fill="#d9b36c"/><rect x="498" y="132" width="7" height="13" rx="2" fill="#3f5149"/><circle cx="501.5" cy="141" r="1.5" fill="#b6d584"/>';
    s +=
      car(123 + shift, 174, "#e1e9e7", 90, false) +
      car(228 + shift, 211, "#89b8bd", 90, false) +
      truck(588 - shift, 250, 90) +
      car(704 - shift, 285, "#d8b361", -90, true) +
      car(335, 66 + shift, "#e9eadd", 180, false) +
      car(413, 393 - shift, "#dee5d9", 0, false) +
      car(454, 352 - shift, "#6b9d9d", 0, false) +
      car(69 + shift, 211, "#9bb3b4", 90, false);
  } else if (scene === 1) {
    s +=
      '<path d="M210 0h355L420 450H65Z" fill="#bdc8bf"/><path d="M225 0h322L402 450H82Z" fill="#697a7b"/><path d="M374 0h22L251 450h-22Z" fill="#c6d0b6"/><path d="M379 0h12L246 450h-12Z" fill="#91ac86"/><path d="M236 0 91 450M535 0 390 450" stroke="#edf0d9" stroke-width="2"/><path d="M286 0 141 450M333 0 188 450M444 0 299 450M491 0 346 450" stroke="#d5ddd0" stroke-width="2" stroke-dasharray="20 20"/>';
    s +=
      building(24, 15, 126, 87, "#bac7c1") +
      building(14, 134, 105, 85, "#c2cec4") +
      building(606, 32, 155, 101, "#bbc7be") +
      building(555, 191, 180, 96, "#c1ccbf") +
      building(502, 344, 214, 88, "#b8c6ba");
    [
      [185, 28, 16],
      [155, 112, 16],
      [125, 260, 13],
      [43, 343, 19],
      [22, 396, 13],
      [583, 45, 15],
      [570, 113, 17],
      [552, 152, 17],
      [491, 274, 19],
      [454, 353, 17],
      [739, 324, 20],
      [776, 200, 17],
      [754, 410, 22],
    ].forEach(function (a) {
      s += tree(a[0], a[1], a[2]);
    });
    s +=
      '<path d="M562 315h229M562 321h229M161 113l18 6" stroke="#bac5b8" stroke-width="2"/>';
    s +=
      car(287 - shift * 0.32, 55 + shift, "#dfe9dd", 18, false) +
      car(228 - shift * 0.32, 218 + shift, "#e6e5dc", 18, false) +
      car(145 - shift * 0.32, 342 + shift, "#93b5b1", 18, false) +
      car(460 + shift * 0.32, 136 - shift, "#dde5dc", 198, false) +
      truck(363 + shift * 0.32, 300 - shift, 198) +
      car(503 + shift * 0.32, 65 - shift, "#e0bc67", 198, true) +
      car(321 - shift * 0.32, 104 + shift, "#87b2b4", 18, false);
  } else {
    s +=
      '<rect x="0" y="0" width="800" height="450" fill="#cad8c8"/><path d="M0 360H252Q397 360 420 251Q450 123 599 123H800" fill="none" stroke="#bac7bb" stroke-width="163"/><path d="M0 360H252Q397 360 420 251Q450 123 599 123H800" fill="none" stroke="#66797a" stroke-width="140"/><path d="M0 360H252Q397 360 420 251Q450 123 599 123H800" fill="none" stroke="#d8d09b" stroke-width="2" stroke-dasharray="20 15"/><path d="M0 325H244Q364 325 389 242Q425 88 593 88H800M0 395H252Q422 395 453 262Q473 158 605 158H800" fill="none" stroke="#cbd6c8" stroke-width="2" stroke-dasharray="16 15"/>';
    s +=
      building(35, 23, 147, 96, "#b8c9bb") +
      building(204, 23, 135, 116, "#bac7bb") +
      building(52, 153, 198, 94, "#bdccbb") +
      building(564, 299, 172, 105, "#b8c7ba");
    [
      [35, 271, 17],
      [105, 274, 15],
      [280, 218, 20],
      [319, 173, 16],
      [354, 41, 18],
      [431, 35, 21],
      [488, 203, 16],
      [539, 256, 16],
      [751, 237, 24],
      [716, 25, 17],
      [674, 235, 19],
      [447, 407, 21],
      [493, 352, 17],
      [781, 421, 21],
    ].forEach(function (a) {
      s += tree(a[0], a[1], a[2]);
    });
    s +=
      '<rect x="586" y="216" width="64" height="11" rx="3" fill="#a0b6a0"/><rect x="609" y="232" width="64" height="11" rx="3" fill="#a0b6a0"/><path d="M28 133h167M269 22v99M581 285h152" stroke="#b1c4ac" stroke-width="3"/>';
    s +=
      car(82 + shift, 340, "#e2e6dc", 90, false) +
      truck(215 + shift, 304, 90) +
      car(149 - shift, 380, "#92b8b9", -90, false) +
      car(563 + shift, 104, "#e8e8db", 90, false) +
      car(714 - shift, 142, "#dcb85d", -90, true) +
      car(430, 238 - shift * 0.5, "#e4e8e0", 20, false) +
      car(341, 331 - shift * 0.3, "#91aeb0", 50, false);
  }
  s += '<path d="M0 0H800V450H0Z" fill="#a4c3b2" opacity=".035"/></svg>';
  return s;
}
