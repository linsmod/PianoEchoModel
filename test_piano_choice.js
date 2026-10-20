// test_piano_choice.js -- 从 piano.html 里抽出 pickVst()/vstPref() 真实代码做单测
// 用法：node test_piano_choice.js
const fs = require('fs');
const vm = require('vm');

const html = fs.readFileSync(__dirname + '/static/piano.html', 'utf8');

// 1) 语法检查（内联脚本整体）
const re = /<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/i;
const m = html.match(re);
try {
  new vm.Script(m[1]);
  console.log('  [ok] piano.html 内联脚本语法通过');
} catch (e) {
  console.log('  [FAIL] 语法: ' + e.message);
  process.exit(1);
}

// 2) 抽取 pickVst 纯函数并求值（保证测的是页面里的真实代码）
//    没有「不使用音源」选项：记住的插件不在了就自动挑第一个，永远不给空
const fn = html.match(/function pickVst\(pref, plugins\) \{[\s\S]*?\n\}/);
if (!fn) { console.log('  [FAIL] 没找到 pickVst()'); process.exit(1); }
const pickVst = new Function(fn[0] + '\nreturn pickVst;')();

const plugins = [{ path: 'A.dll', name: 'A' }, { path: 'B.dll', name: 'B' }];
const cases = [
  // [pref, plugins, 期望, 说明]
  ['', plugins, 'A.dll', '首次使用（无记忆）-> 自动选第一个（会真正加载）'],
  ['B.dll', plugins, 'B.dll', '记住的插件仍存在 -> 选它'],
  ['Z.dll', plugins, 'A.dll', '记住的插件已不存在 -> 自动选第一个（不留空）'],
  ['', [], '', '没有任何插件 -> 空（步骤会标 warn 而不是绿勾）'],
];
let bad = 0;
for (const [pref, list, want, desc] of cases) {
  const got = pickVst(pref, list);
  const ok = got === want;
  if (!ok) bad++;
  console.log(`  [${ok ? 'ok' : 'FAIL'}] ${desc}  got=${JSON.stringify(got)}`);
}

// 3) MIDI 自动接入：打开页面就能弹（pickMidi 同样从页面里抽真实代码）
//    没有「不接入」选项：设备列表非空就一定接一个
const fnM = html.match(/function pickMidi\(pref, prefName, devices\) \{[\s\S]*?\n\}/);
if (!fnM) { console.log('  [FAIL] 没找到 pickMidi()'); process.exit(1); }
const pickMidi = new Function(fnM[0] + '\nreturn pickMidi;')();

const mdevs = [{ index: 0, name: 'Keyboard A' }, { index: 1, name: 'Keyboard B' }];
const mcases = [
  // [pref, prefName, devices, 期望, 说明]
  ['', '', mdevs, '0', '首次打开（无记忆）-> 自动接入第一个设备'],
  ['1', 'Keyboard B', mdevs, '1', '记住的设备还存在 -> 用它'],
  ['1', 'Keyboard A', mdevs, '0', '设备插拔后索引漂移 -> 按名称找回'],
  ['9', '', mdevs, '0', '记住的索引已不存在 -> 退化为自动接第一个'],
  ['__none__', '', mdevs, '0', '旧数据里的「不接入」标记 -> 当作没选，自动接入'],
  ['', '', [], '', '没有任何 MIDI 输入设备 -> 空（步骤标 warn）'],
];
for (const [pref, nm, list, want, desc] of mcases) {
  const got = pickMidi(pref, nm, list);
  const ok = got === want;
  if (!ok) bad++;
  console.log(`  [${ok ? 'ok' : 'FAIL'}] ${desc}  got=${JSON.stringify(got)}`);
}

console.log(bad ? 'FAILED' : 'ALL PIANO CHOICE TESTS PASSED');
process.exit(bad ? 1 : 0);
