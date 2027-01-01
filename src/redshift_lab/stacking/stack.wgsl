const MISSING = -3e38;
const HUGE = 3e38;
const STEPS = 2048.0;

struct Work {
  width: u32, rows: u32, count: u32, light: u32,
  source_width: i32, source_height: i32, source_first: i32,
  step: u32, top: u32, node_columns: u32,
  corrected: u32, limit: f32, sky: f32, signal: f32, weight: f32,
  reach: i32, calm: f32, high: f32, low: f32, grow: f32, cap: f32, scale: f32,
  first: u32, last: u32,
  start: f32, bytes: u32, trail_width: u32, trail_rows: u32,
}

struct Node { x: i32, y: i32, u: f32, v: f32, gain: f32, offset: f32, scale: f32, none: f32 }

struct Light { variance: f32, gain: f32, above: f32, below: f32, weight: f32, signal: f32, share: f32, none: f32 }

struct Between { first: u32, second: u32, along: f32, none: f32 }

@group(0) @binding(0) var<storage, read> w: Work;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read> nodes: array<Node>;
@group(0) @binding(3) var<storage, read> lanczos: array<f32>;
@group(0) @binding(4) var<storage, read_write> cube: array<f32>;
@group(0) @binding(5) var<storage, read_write> factors: array<f32>;
@group(0) @binding(6) var<storage, read> lights: array<Light>;
@group(0) @binding(7) var<storage, read> levels: array<vec2f>;
@group(0) @binding(8) var<storage, read> places: array<Between>;
@group(0) @binding(9) var<storage, read_write> faintest: array<f32>;
@group(0) @binding(10) var<storage, read_write> centre: array<f32>;
@group(0) @binding(11) var<storage, read_write> contrast: array<f32>;
@group(0) @binding(12) var<storage, read_write> marks: array<u32>;
@group(0) @binding(13) var<storage, read_write> wider: array<u32>;
@group(0) @binding(14) var<storage, read_write> packed: array<u32>;
@group(0) @binding(15) var<storage, read_write> sums: array<vec4f>;
@group(0) @binding(16) var<storage, read_write> counts: array<u32>;
@group(0) @binding(17) var<storage, read> rejected: array<u32>;
@group(0) @binding(18) var<storage, read> trail: array<u32>;
@group(0) @binding(19) var<storage, read_write> totals: array<atomic<u32>, 2>;
@group(0) @binding(20) var<storage, read> calm_light: array<f32>;
@group(0) @binding(21) var<storage, read> lines: array<vec2i>;

fn is_number(bits: u32) -> bool { return (bits & 0x7f800000u) != 0x7f800000u; }
fn is_there(z: f32) -> bool { return z > -1e38; }

struct Seen { value: f32, factor: f32, share: f32 }

fn look(x: u32, y: u32) -> Seen {
  let across = (f32(x) + 0.5) / f32(w.step);
  let down = (f32(w.top + y) + 0.5) / f32(w.step);
  let i = u32(across);
  let j = u32(down);
  let u = across - f32(i);
  let v = down - f32(j);
  let at = j * w.node_columns + i;
  let a = nodes[at];
  let b = nodes[at + 1u];
  let c = nodes[at + w.node_columns];
  let d = nodes[at + w.node_columns + 1u];
  let base = vec2i(a.x, a.y);
  let pa = vec2f(a.u, a.v);
  let pb = vec2f(vec2i(b.x, b.y) - base) + vec2f(b.u, b.v);
  let pc = vec2f(vec2i(c.x, c.y) - base) + vec2f(c.u, c.v);
  let pd = vec2f(vec2i(d.x, d.y) - base) + vec2f(d.u, d.v);
  let place = mix(mix(pa, pc, v), mix(pb, pd, v), u) - 0.5;
  let whole = floor(place);
  let part = place - whole;
  let p = base + vec2i(whole);
  if (p.x < 2 || p.y < 2 || p.x >= w.source_width - 3 || p.y >= w.source_height - 3) {
    return Seen(MISSING, 0.0, 0.0);
  }
  let column = u32(part.x * STEPS + 0.5) * 6u;
  let row = u32(part.y * STEPS + 0.5) * 6u;
  var total = 0.0;
  var wide = 0.0;
  var tall = 0.0;
  var lowest = HUGE;
  var highest = -HUGE;
  var whole_light = true;
  for (var r = 0u; r < 6u; r++) {
    let first = u32((p.y - 2 + i32(r) - w.source_first) * w.source_width + p.x - 2);
    var sum = 0.0;
    for (var q = 0u; q < 6u; q++) {
      let bits = source[first + q];
      whole_light = whole_light && is_number(bits);
      let z = bitcast<f32>(bits);
      sum += lanczos[column + q] * z;
      if (r >= 1u && r <= 4u && q >= 1u && q <= 4u) {
        lowest = min(lowest, z);
        highest = max(highest, z);
      }
    }
    let h = lanczos[row + r];
    let l = lanczos[column + r];
    total += h * sum;
    wide += l * l;
    tall += h * h;
  }
  var seen = Seen(max(total, lowest), wide * tall, 1.0);
  if (w.corrected != 0u) {
    let ga = vec3f(a.gain, a.offset, a.scale);
    let gb = vec3f(b.gain, b.offset, b.scale);
    let gc = vec3f(c.gain, c.offset, c.scale);
    let gd = vec3f(d.gain, d.offset, d.scale);
    let how = mix(mix(ga, gc, v), mix(gb, gd, v), u);
    seen.value = seen.value / w.signal * how.x - how.y;
    seen.factor *= how.x * how.x;
    seen.share = how.z * how.z;
  } else {
    seen.value = (seen.value - w.sky) / w.signal;
  }
  if (highest >= w.limit) { seen.factor = -seen.factor; }
  if (!whole_light) { seen.value = MISSING; }
  return seen;
}

@compute @workgroup_size(16, 16)
fn load(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= w.width || id.y >= w.rows) { return; }
  let seen = look(id.x, id.y);
  let at = (id.y * w.width + id.x) * w.count + w.light;
  cube[at] = seen.value;
  factors[at] = seen.factor;
}

fn kth(first: u32, k: u32, least: f32, most: f32) -> f32 {
  var low = least;
  var high = most;
  while (low < high) {
    var middle = low + (high - low) * 0.5;
    if (middle >= high) { middle = low; }
    var below = 0u;
    var under = low;
    var over = high;
    for (var i = 0u; i < w.count; i++) {
      let z = cube[first + i];
      if (!is_there(z)) { continue; }
      if (z <= middle) {
        below++;
        under = max(under, z);
      } else {
        over = min(over, z);
      }
    }
    if (below > k) { high = under; } else { low = over; }
  }
  return low;
}

fn median(first: u32) -> f32 {
  var found = 0u;
  var low = HUGE;
  var high = -HUGE;
  for (var i = 0u; i < w.count; i++) {
    let z = cube[first + i];
    if (is_there(z)) {
      found++;
      low = min(low, z);
      high = max(high, z);
    }
  }
  if (found == 0u) { return MISSING; }
  let upper = kth(first, found / 2u, low, high);
  if (found % 2u == 1u) { return upper; }
  var smaller = 0u;
  var next = low;
  for (var i = 0u; i < w.count; i++) {
    let z = cube[first + i];
    if (is_there(z) && z < upper) {
      smaller++;
      next = max(next, z);
    }
  }
  if (smaller < found / 2u) { next = upper; }
  return 0.5 * (next + upper);
}

@compute @workgroup_size(16, 16)
fn only_median(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= w.width || id.y >= w.rows) { return; }
  let pixel = id.y * w.width + id.x;
  centre[pixel] = median(pixel * w.count);
}

@compute @workgroup_size(16, 16)
fn prepare(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= w.width || id.y >= w.rows) { return; }
  let pixel = id.y * w.width + id.x;
  let first = pixel * w.count;
  var shortest = HUGE;
  for (var i = 0u; i < w.count; i++) {
    if (factors[first + i] > 0.0) { shortest = min(shortest, lights[i].signal); }
  }
  faintest[pixel] = shortest;
  let h = places[id.x];
  let v = places[w.width + id.y];
  let boxes = w.bytes;
  for (var i = 0u; i < w.count; i++) {
    let at = first + i;
    var factor = factors[at];
    if (factor < 0.0) {
      factor = -factor;
      if (shortest <= lights[i].signal * (2.0 / 3.0)) { cube[at] = MISSING; }
    }
    let map = i * boxes;
    let upper = mix(levels[map + v.first + h.first], levels[map + v.first + h.second], h.along);
    let lower = mix(levels[map + v.second + h.first], levels[map + v.second + h.second], h.along);
    let level = mix(upper, lower, v.along);
    if (is_there(cube[at])) { cube[at] -= level.x; }
    let noise = max(level.y, 1.0);
    factors[at] = factor * noise * noise;
  }
  centre[pixel] = median(first);
}

@compute @workgroup_size(16, 16)
fn spread(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= w.width || id.y >= w.rows) { return; }
  var low = HUGE;
  var high = -HUGE;
  let x = i32(id.x);
  let y = i32(id.y);
  for (var j = max(y - w.reach, 0); j <= min(y + w.reach, i32(w.rows) - 1); j++) {
    for (var i = max(x - w.reach, 0); i <= min(x + w.reach, i32(w.width) - 1); i++) {
      let z = centre[u32(j) * w.width + u32(i)];
      if (is_there(z)) {
        low = min(low, z);
        high = max(high, z);
      }
    }
  }
  contrast[id.y * w.width + id.x] = max(select(0.0, high - low, high > low) - w.calm, 0.0);
}

@compute @workgroup_size(16, 16)
fn clip(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= w.width || id.y >= w.rows) { return; }
  let pixel = id.y * w.width + id.x;
  let first = pixel * w.count;
  let words = (w.count + 31u) / 32u;
  for (var k = 0u; k < words; k++) { marks[pixel * words + k] = 0u; }
  var m = centre[pixel];
  let t = contrast[pixel];
  var found = 0u;
  var of_median = 0.0;
  var total = 0.0;
  for (var i = 0u; i < w.count; i++) {
    if (is_there(cube[first + i])) {
      let light = lights[i];
      found++;
      total += light.weight;
      of_median += light.weight * light.weight * (light.variance + light.gain * max(m, 0.0)) * factors[first + i];
    }
  }
  if (found < 3u) {
    for (var i = 0u; i < w.count; i++) { factors[first + i] = 0.0; }
    return;
  }
  of_median *= 1.57 / (total * total);
  for (var turn = 0u; turn < 4u; turn++) {
    var changed = false;
    var sum = 0.0;
    total = 0.0;
    for (var i = 0u; i < w.count; i++) {
      let z = cube[first + i];
      if (!is_there(z)) { continue; }
      let light = lights[i];
      let d = z - m;
      let e = sqrt((light.variance + light.gain * max(m, 0.0)) * factors[first + i] + of_median);
      let off = d > w.high * e + light.above * t || d < -w.low * e - light.below * t;
      let word = pixel * words + i / 32u;
      let bit = 1u << (i % 32u);
      if (off != ((marks[word] & bit) != 0u)) {
        changed = true;
        marks[word] ^= bit;
      }
      if (!off) {
        sum += light.weight * z;
        total += light.weight;
      }
    }
    if (total <= 0.0) { break; }
    m = sum / total;
    of_median = 0.0;
    if (!changed && turn > 0u) { break; }
  }
  centre[pixel] = m;
  for (var i = 0u; i < w.count; i++) {
    let at = first + i;
    if (!is_there(cube[at])) {
      factors[at] = 0.0;
      continue;
    }
    let light = lights[i];
    let up = light.above * t;
    let down = light.below * t;
    var z = cube[at] - m;
    if (z > up) { z -= up; } else if (z < -down) { z += down; } else { z = 0.0; }
    let e = sqrt((light.variance + light.gain * max(m, 0.0)) * light.share * max(factors[at], 1e-6));
    factors[at] = clamp(z / e, -8.0, 8.0);
  }
}

@compute @workgroup_size(16, 16)
fn halve(@builtin(global_invocation_id) id: vec3u) {
  let width = w.width / 2u;
  let stride = (width + 3u) / 4u;
  if (id.x >= stride || id.y >= (w.last - w.first) / 2u) { return; }
  let words = (w.count + 31u) / 32u;
  var out = 0u;
  for (var n = 0u; n < 4u; n++) {
    let x = id.x * 4u + n;
    if (x >= width) { break; }
    var total = 0.0;
    for (var j = 0u; j < 2u; j++) {
      for (var i = 0u; i < 2u; i++) {
        let pixel = (w.first + 2u * id.y + j) * w.width + 2u * x + i;
        let z = factors[pixel * w.count + id.z];
        let on = (marks[pixel * words + id.z / 32u] >> (id.z % 32u)) & 1u;
        total += select(z, clamp(z, -w.cap, w.cap), on == 1u);
      }
    }
    let value = i32(round(clamp(total / 4.0 * w.scale, -127.0, 127.0)));
    out |= (bitcast<u32>(value) & 0xffu) << (8u * n);
  }
  packed[(id.z * ((w.last - w.first) / 2u) + id.y) * stride + id.x] = out;
}

fn grown(x: u32, y: u32, word: u32, own: u32, near: u32) -> u32 {
  var left = near & ~own;
  var out = own;
  while (left != 0u) {
    let bit = firstTrailingBit(left);
    left &= left - 1u;
    if (abs(factors[(y * w.width + x) * w.count + word * 32u + bit]) > w.grow) { out |= 1u << bit; }
  }
  return out;
}

@compute @workgroup_size(16, 16)
fn grow_once(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= w.width || id.y >= w.rows) { return; }
  let words = (w.count + 31u) / 32u;
  for (var k = 0u; k < words; k++) {
    var near = 0u;
    for (var j = max(id.y, 1u) - 1u; j <= min(id.y + 1u, w.rows - 1u); j++) {
      for (var i = max(id.x, 1u) - 1u; i <= min(id.x + 1u, w.width - 1u); i++) {
        near |= marks[(j * w.width + i) * words + k];
      }
    }
    let at = (id.y * w.width + id.x) * words + k;
    wider[at] = grown(id.x, id.y, k, marks[at], near);
  }
}

@compute @workgroup_size(16, 16)
fn grow_again(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= w.width || id.y >= w.rows) { return; }
  let words = (w.count + 31u) / 32u;
  let pixel = id.y * w.width + id.x;
  var dark = 0u;
  for (var k = 0u; k < words; k++) {
    var near = 0u;
    for (var j = max(id.y, 1u) - 1u; j <= min(id.y + 1u, w.rows - 1u); j++) {
      for (var i = max(id.x, 1u) - 1u; i <= min(id.x + 1u, w.width - 1u); i++) {
        near |= wider[(j * w.width + i) * words + k];
      }
    }
    let at = pixel * words + k;
    let all = grown(id.x, id.y, k, wider[at], near);
    marks[at] = all;
    var left = all;
    while (left != 0u) {
      let i = k * 32u + firstTrailingBit(left);
      left &= left - 1u;
      let z = cube[pixel * w.count + i];
      if (is_there(z) && z < centre[pixel]) { dark++; }
    }
  }
  contrast[pixel] = f32(dark);
}

@compute @workgroup_size(16, 16)
fn pack(@builtin(global_invocation_id) id: vec3u) {
  let stride = (w.width + 31u) / 32u;
  if (id.x >= stride || id.y >= w.last - w.first) { return; }
  let words = (w.count + 31u) / 32u;
  var out = 0u;
  for (var n = 0u; n < min(32u, w.width - id.x * 32u); n++) {
    let pixel = (w.first + id.y) * w.width + id.x * 32u + n;
    let on = (marks[pixel * words + id.z / 32u] >> (id.z % 32u)) & 1u;
    out |= on << ((n & 24u) + 7u - (n & 7u));
  }
  packed[(id.z * (w.last - w.first) + id.y) * stride + id.x] = out;
}

fn byte_of(word: u32, at: u32) -> u32 { return (word >> (8u * (at & 3u))) & 0xffu; }

@compute @workgroup_size(16, 16)
fn add(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= w.width || id.y >= w.rows) { return; }
  let pixel = id.y * w.width + id.x;
  let seen = look(id.x, id.y);
  let clipped = seen.factor < 0.0 && faintest[pixel] <= w.signal * (2.0 / 3.0);
  if (!is_there(seen.value) || clipped) {
    atomicAdd(&totals[1], 1u);
    return;
  }
  let weight = w.weight * seen.share;
  let sum = vec2f(weight * seen.value, weight);
  let at = id.y * w.bytes + (id.x >> 3u);
  var off = ((byte_of(rejected[at >> 2u], at) >> (7u - (id.x & 7u))) & 1u) == 1u;
  let half = vec2u(id.x, w.first + id.y) / 2u;
  if (half.x < w.trail_width && half.y < w.trail_rows) {
    let there = half.y * w.trail_width + half.x;
    off = off || byte_of(trail[there >> 2u], there) != 0u;
  }
  if (off) {
    sums[pixel] += vec4f(0.0, 0.0, sum);
    counts[pixel] += 0x10001u;
    atomicAdd(&totals[0], 1u);
  } else {
    sums[pixel] += vec4f(sum, sum);
    counts[pixel] += 1u;
  }
}

@compute @workgroup_size(16, 16)
fn find_lines(@builtin(global_invocation_id) id: vec3u) {
  let stride = (w.width + 3u) / 4u;
  if (id.x >= stride || id.y >= w.rows) { return; }
  let size = vec2i(i32(w.rows), i32(w.width));
  let reach = i32(w.step / 2u);
  let least = f32(w.step) * 0.5;
  var out = 0u;
  for (var n = 0u; n < 4u; n++) {
    let here = vec2i(i32(id.y), i32(id.x * 4u + n));
    var best = w.start;
    var which = 255u;
    if (here.y < size.y) {
      let inside = all(here >= vec2i(reach)) && all(here < size - reach);
      for (var d = 0u; d < w.count; d++) {
        var total = 0.0;
        var seen = 0.0;
        if (inside) {
          seen = f32(w.step);
          let needed = best * sqrt(seen);
          for (var k = 0u; k < w.step; k++) {
            let p = here + lines[d * w.step + k];
            total += calm_light[u32(p.x * size.y + p.y)];
            if (total + w.cap * f32(w.step - 1u - k) < needed - 0.01) { break; }
          }
        } else {
          for (var k = 0u; k < w.step; k++) {
            let p = here + lines[d * w.step + k];
            if (all(p >= vec2i(0)) && all(p < size)) {
              total += calm_light[u32(p.x * size.y + p.y)];
              seen += 1.0;
            }
          }
          if (seen <= least) { continue; }
        }
        let value = total / sqrt(seen);
        if (value > best) {
          best = value;
          which = d;
        }
      }
    }
    out |= which << (8u * n);
  }
  packed[id.y * stride + id.x] = out;
}
