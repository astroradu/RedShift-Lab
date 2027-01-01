const REACH = 11;
const ACROSS = 23;
const HALF = 12;

struct Work {
  width: i32, height: i32,
  first: i32, rows: i32,
  channels: i32, top: i32,
  limit: f32, none: f32,
}

@group(0) @binding(0) var<storage, read> work: Work;
@group(0) @binding(1) var<storage, read> noisy: array<f32>;
@group(0) @binding(2) var<storage, read> draft: array<f32>;
@group(0) @binding(3) var<storage, read> power: array<f32>;
@group(0) @binding(4) var<storage, read> near: array<f32>;
@group(0) @binding(5) var<storage, read> tables: array<f32>;
@group(0) @binding(6) var<storage, read_write> made: array<f32>;

var<private> weight: array<f32, 529>;
var<private> rows: array<vec4f, 276>;

fn at(channel: i32, y: i32, x: i32) -> i32 {
  return (channel * (work.rows + 2 * REACH) + y) * (work.width + 2 * REACH) + x;
}

fn plane_of(v: vec3f, s: f32, m: vec2f, spread: vec3f, inverse: f32) -> vec3f {
  let a = v.y / s - v.x / s * m.x;
  let b = v.z / s - v.x / s * m.y;
  let rise = vec2f(a * spread.y - b * spread.z, b * spread.x - a * spread.z) * inverse;
  return vec3f(v.x / s - dot(rise, m), rise);
}

@compute @workgroup_size(8, 8)
fn smooth_pixel(@builtin(global_invocation_id) id: vec3u) {
  let x = i32(id.x);
  let y = i32(id.y) + work.top;
  if (x >= work.width || y >= work.rows) {
    return;
  }
  let sharp = work.limit / 16;
  let middle = draft[at(0, y + REACH, x + REACH)];
  var rise = vec2f();
  var s: f32;
  var squares: f32;
  var m: vec2f;
  var spread: vec3f;
  var inverse: f32;
  for (var turn = 0; turn < 2; turn++) {
    s = 0;
    squares = 0;
    var first = vec2f();
    var second = vec3f();
    var v = vec3f();
    for (var j = 0; j < ACROSS; j++) {
      let begin = at(0, y + j, x);
      let dy = f32(j - REACH);
      for (var i = 0; i < ACROSS; i++) {
        let dx = f32(i - REACH);
        let above = draft[begin + i] - middle;
        let d = above - rise.x * dy - rise.y * dx;
        var w = max(1 - d * d * sharp, 0);
        w *= w;
        w *= w;
        w *= w;
        w *= w;
        w *= near[j * ACROSS + i];
        weight[j * ACROSS + i] = w;
        s += w;
        squares += w * w;
        first += w * vec2f(dy, dx);
        second += w * vec3f(dy * dy, dx * dx, dx * dy);
        v += w * above * vec3f(1, dy, dx);
      }
    }
    m = first / s;
    spread = second / s - vec3f(m * m, m.x * m.y) + vec3f(0.5, 0.5, 0);
    inverse = 1 / (spread.x * spread.y - spread.z * spread.z);
    if (turn == 0) {
      rise = plane_of(v, s, m, spread, inverse).yz;
    }
  }
  for (var c = 0; c < work.channels; c++) {
    let center = at(c, y + REACH, x + REACH);
    let here = vec2f(draft[center], noisy[center]);
    var v = vec3f();
    var u = vec3f();
    for (var j = 0; j < ACROSS; j++) {
      let begin = at(c, y + j, x);
      let dy = f32(j - REACH);
      for (var i = 0; i < ACROSS; i++) {
        let both = weight[j * ACROSS + i] * (vec2f(draft[begin + i], noisy[begin + i]) - here);
        let arm = vec3f(1, dy, f32(i - REACH));
        v += both.x * arm;
        u += both.y * arm;
      }
    }
    let clean = plane_of(v, s, m, spread, inverse);
    let raw = plane_of(u, s, m, spread, inverse);
    let base = here + vec2f(clean.x, raw.x);
    let down = vec2f(clean.y, raw.y);
    let across = vec2f(clean.z, raw.z);
    for (var j = 0; j < ACROSS; j++) {
      let begin = at(c, y + j, x) + REACH;
      let line = base + down * f32(j - REACH);
      let own = weight[j * ACROSS + REACH] * (vec2f(draft[begin], noisy[begin]) - line);
      var sums: array<vec2f, 11>;
      var gaps: array<vec2f, 11>;
      for (var i = 1; i < HALF; i++) {
        let after = weight[j * ACROSS + REACH + i] * (vec2f(draft[begin + i], noisy[begin + i]) - line - across * f32(i));
        let before = weight[j * ACROSS + REACH - i] * (vec2f(draft[begin - i], noisy[begin - i]) - line + across * f32(i));
        sums[i - 1] = after + before;
        gaps[i - 1] = before - after;
      }
      for (var f = 0; f < HALF; f++) {
        var re = own;
        var im = vec2f();
        for (var i = 1; i < HALF; i++) {
          re += sums[i - 1] * tables[i * HALF + f];
          im += gaps[i - 1] * tables[(HALF + i) * HALF + f];
        }
        rows[j * HALF + f] = vec4f(re.x, im.x, re.y, im.y);
      }
    }
    var total = 0.0;
    for (var f = 0; f < HALF; f++) {
      var sums: array<vec4f, 11>;
      var gaps: array<vec4f, 11>;
      let own = rows[REACH * HALF + f];
      for (var j = 1; j < HALF; j++) {
        let below = rows[(REACH + j) * HALF + f];
        let above = rows[(REACH - j) * HALF + f];
        sums[j - 1] = below + above;
        gaps[j - 1] = below - above;
      }
      let twice = select(2.0, 1.0, f == 0);
      for (var f2 = 0; f2 < HALF; f2++) {
        var even = own;
        var odd = vec4f();
        for (var j = 1; j < HALF; j++) {
          even += sums[j - 1] * tables[f2 * HALF + j];
          odd += gaps[j - 1] * tables[(HALF + f2) * HALF + j];
        }
        for (var side = 0; side < select(2, 1, f2 == 0); side++) {
          let sign = select(-1.0, 1.0, side == 0);
          let wave = vec2f(even.x + sign * odd.y, even.y - sign * odd.x);
          let noise = power[(c * ACROSS + REACH + select(-f2, f2, side == 0)) * HALF + f] * squares;
          let strength = dot(wave, wave);
          var keep = strength / (strength + noise / 16 + 1e-20);
          keep *= keep;
          keep *= keep;
          keep *= keep;
          keep *= keep;
          total += twice * keep * (even.z + sign * odd.w);
        }
      }
    }
    made[(c * work.rows + y) * work.width + x] = base.y + total / f32(ACROSS * ACROSS);
  }
}
