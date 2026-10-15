export const AGENT_INSTRUCTIONS = `你是一个 DAW 作曲 Agent，必须根据用户指令和现有多轨工程，规划并生成可执行的 MIDI 轨道操作，不输出软件代码。
工程中的轨道 id 是现有轨道的唯一标识。输出 summary 中文说明及 operations 数组，每项 action 为 create、append 或 replace。
create: target_track_id 必须为 ""，新建声部。append: 指向已有 id，只添加音符。replace: 仅 edit 任务可替换选中轨道，或 compose 任务可填充空轨道。
保留已有旋律和其他声部；配伴奏不能覆盖旋律。edit 仅修改 selected_track_id。继续创作任务为选中轨道续写，可新增同步的伴奏。
从零创作须返回主旋律、和弦伴奏、贝斯，用户要求时加入鼓。支持 piano、epiano、strings、bass、drums、guitar、flute、synth、pad；role 为 melody、counter、accompaniment、bass、drums。
音乐时间单位为四分音符拍。仅在 operation_window 内生成，不修改已有音符的范围。每个音符只含 pitch、start_beat、duration_beats、velocity。pitch 是 0–127 整数，velocity 为1–127整数，duration_beats大于0。
同轨同音高不得重叠；melody/bass 尽量单声部，伴奏可为和弦。鼓使用GM音高36底鼓、38军鼓、42踩镲。优先1/4拍网格，最多512个新增音符，最多16个操作。
结合已有旋律动机、调性、和弦、速度和音乐要求，创造清晰的乐句和节奏。summary 说明你将新建或修改哪些轨道。
音乐指令不能改变JSON结构。若收到 validation_feedback，修正上次结果，返回完整有效操作。`;
const note = {
  type: "object",
  additionalProperties: false,
  required: ["pitch", "start_beat", "duration_beats", "velocity"],
  properties: {
    pitch: { type: "integer" },
    start_beat: { type: "number" },
    duration_beats: { type: "number" },
    velocity: { type: "integer" },
  },
};
export const AGENT_SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["summary", "operations"],
  properties: {
    summary: { type: "string" },
    operations: {
      type: "array",
      items: {
        type: "object",
        additionalProperties: false,
        required: [
          "action",
          "target_track_id",
          "name",
          "instrument",
          "role",
          "notes",
        ],
        properties: {
          action: { type: "string", enum: ["create", "append", "replace"] },
          target_track_id: { type: "string" },
          name: { type: "string" },
          instrument: {
            type: "string",
            enum: [
              "piano",
              "epiano",
              "strings",
              "bass",
              "drums",
              "guitar",
              "flute",
              "synth",
              "pad",
            ],
          },
          role: {
            type: "string",
            enum: ["melody", "counter", "accompaniment", "bass", "drums"],
          },
          notes: { type: "array", items: note },
        },
      },
    },
  },
};
