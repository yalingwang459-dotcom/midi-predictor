#include <JuceHeader.h>
#include "Score.h"
#include "ProjectIO.h"
#include "StudioEngine.h"
#include "Text.h"
#include "AIClient.h"
#include "AISuggestion.h"
#include "NextNoteSuggestion.h"
#include "AudioMelodySuggestion.h"
using studio::uiText;

namespace {
studio::Score blank() {
    studio::Score score;
    studio::Track track; track.id = juce::Uuid().toString().toStdString();
    score.tracks.push_back(track); return score;
}
class Studio final : public juce::Component, private juce::Timer {
public:
    Studio() : history(blank()) {
        setSize(1200, 800);
        setWantsKeyboardFocus(true);
        addAndMakeVisible(noteCompletion);
        for(auto* control:std::initializer_list<juce::Component*>{&policyEnabled,&policyKey,&policyLow,&policyHigh,&policyHorizontal,&policyClosing}) addAndMakeVisible(control);
        policyEnabled.setToggleState(true,juce::dontSendNotification); policyHorizontal.setToggleState(true,juce::dontSendNotification);
        policyKey.addItem(uiText("调性未指定"),1);
        const char* keyNames[]={"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
        for(int i=0;i<12;++i) { policyKey.addItem(juce::String(keyNames[i])+uiText("大调"),i*2+2); policyKey.addItem(juce::String(keyNames[i])+uiText("小调"),i*2+3); }
        policyKey.setSelectedId(1,juce::dontSendNotification);
        for(int i=0;i<128;++i) { const auto name=juce::String(keyNames[i%12])+juce::String(i/12-1); policyLow.addItem(uiText("最低 ")+name,i+1); policyHigh.addItem(uiText("最高 ")+name,i+1); }
        policyLow.setSelectedId(49,juce::dontSendNotification);policyHigh.setSelectedId(85,juce::dontSendNotification);
        auto policyChanged=[this] {
            const bool enabled=policyEnabled.getToggleState();
            policyKey.setEnabled(enabled);policyLow.setEnabled(enabled);policyHigh.setEnabled(enabled);policyHorizontal.setEnabled(enabled);
            policyClosing.setEnabled(enabled && policyKey.getSelectedId()>1);
            if(policyKey.getSelectedId()==1)policyClosing.setToggleState(false,juce::dontSendNotification);
            stopPlayback();invalidateNote();scheduleNote();
        };
        policyEnabled.onClick=policyHorizontal.onClick=policyClosing.onClick=policyChanged;
        policyKey.onChange=policyLow.onChange=policyHigh.onChange=policyChanged;
        policyClosing.setEnabled(false);

        addAndMakeVisible(noteModel);
        noteModel.addItem(uiText("旧版单音模型"),1); noteModel.addItem(uiText("原模型（SkyTNT）"),2);
        noteModel.addItem(uiText("研究对照 · 种子17"),3); noteModel.addItem(uiText("研究进度 · 种子17"),4); noteModel.addItem(uiText("重复训练 · 种子17"),5);
        noteModel.addItem(uiText("研究对照 · 种子29"),6); noteModel.addItem(uiText("研究进度 · 种子29"),7); noteModel.addItem(uiText("重复训练 · 种子29"),8);
        noteModel.setSelectedId(3,juce::dontSendNotification);
        noteModel.onChange=[this] { stopPlayback(); invalidateNote();
            const bool research=noteModel.getSelectedId()>=3;
            if(research) { loopGuard.setToggleState(false,juce::dontSendNotification);policyEnabled.setToggleState(false,juce::dontSendNotification); }
            loopGuard.setEnabled(!research);policyEnabled.setEnabled(!research);loopGuard.setButtonText(research ? uiText("研究原始输出") : uiText("同音保护（最多4次）"));scheduleNote(); };
        addAndMakeVisible(loopGuard); loopGuard.setToggleState(false,juce::dontSendNotification); loopGuard.setEnabled(false); policyEnabled.setEnabled(false);
        loopGuard.onClick=[this] { invalidateNote(); scheduleNote(); };
        addAndMakeVisible(predictionEvidence);
        predictionEvidence.setMultiLine(true); predictionEvidence.setReadOnly(true); predictionEvidence.setScrollbarsShown(true);
        predictionEvidence.setText(uiText("预测依据：写入音符后，显示真实音高候选排名。分数不是好听程度，也不是准确率。"));
        noteCompletion.setToggleState(true,juce::dontSendNotification);
        noteCompletion.onClick=[this] { invalidateNote(); if(noteCompletion.getToggleState()) scheduleNote(); };
        for (auto* button : {&play, &stop, &add, &open, &save, &importMidi, &importAudio, &exportMidi, &undo, &redo, &mute, &solo, &checkAI, &continueAI, &arrangeAI, &previewAI, &acceptAI, &cancelAI, &analyzeHarmony, &loadFont, &compareFont, &autoArrange}) addAndMakeVisible(button);
        for(auto* toggle:{&useGuitar,&useBass,&useStrings,&useDrums, &guideHarmony, &roomSound, &showAdvanced}) addAndMakeVisible(toggle);
        for (auto* label : {&status, &title, &clock, &model, &timelineTitle, &rollTitle, &tempoTitle, &volumeTitle, &panTitle, &autoHint}) addAndMakeVisible(label);
        for (auto* control : std::initializer_list<juce::Component*>{&instrument, &trackChoice, &tempo, &volume, &pan, &arrangeStart, &arrangeLength, &arrangeLabel, &chordEditor, &harmonyReport, &soundLabel}) addAndMakeVisible(control);
        title.setText(uiText("Midi Studio · 原生桌面开发版 0.9.2 · 研究模型检查（未验收）"), juce::dontSendNotification);
        arrangeLabel.setText(uiText("编配乐器 / 从小节"),juce::dontSendNotification);
        for(auto* toggle:{&useGuitar,&useBass,&useStrings}) toggle->setToggleState(true,juce::dontSendNotification);
        arrangeStart.setRange(1,64,1); arrangeStart.setValue(1); arrangeStart.setTextBoxStyle(juce::Slider::TextBoxLeft,false,45,24);
        arrangeLength.addItem(uiText("编配1小节"),1); arrangeLength.addItem(uiText("编配2小节"),2); arrangeLength.addItem(uiText("编配4小节"),4); arrangeLength.setSelectedId(2);
        chordEditor.setInputRestrictions(200);
        chordEditor.setTextToShowWhenEmpty(uiText("每小节一个和弦，例如 C | Am；留空自动分析"),juce::Colours::grey);
        guideHarmony.setToggleState(false,juce::dontSendNotification);
        harmonyReport.setMultiLine(true); harmonyReport.setReadOnly(true); harmonyReport.setScrollbarsShown(true);
        harmonyReport.setText(uiText("先点分析和声，查看整段旋律的时值、重拍依据与备选和弦；这些是规则估计，不是风格识别或概率。"));
        soundLabel.setText(engine.hasSoundFont() ? uiText("音源：GeneralUser GS 2.0.3（完整SF2）") : uiText("音源：旧版内置采样；可加载SF2"),juce::dontSendNotification);
        roomSound.onClick=[this] { stopPlayback(); engine.setRoom(roomSound.getToggleState()); };
        compareFont.onClick=[this] { stopPlayback(); fontEnabled=!fontEnabled; engine.useSoundFont(fontEnabled); soundLabel.setText(fontEnabled && engine.hasSoundFont() ? uiText("音源：SF2采样库") : uiText("音源：旧版内置采样"),juce::dontSendNotification); };
        loadFont.onClick=[this] {
            stopPlayback(); chooser=std::make_unique<juce::FileChooser>(uiText("选择完整GM SoundFont音源"),juce::File(),"*.sf2");
            chooser->launchAsync(juce::FileBrowserComponent::openMode|juce::FileBrowserComponent::canSelectFiles,
                [safe=juce::Component::SafePointer<Studio>(this)](const juce::FileChooser& result) { if(safe && result.getResult().existsAsFile()) safe->run([&] { safe->engine.loadSoundFont(result.getResult()); safe->fontEnabled=true; safe->engine.useSoundFont(true); safe->soundLabel.setText(uiText("音源：")+result.getResult().getFileName(),juce::dontSendNotification); }); });
        };
        autoArrange.setColour(juce::TextButton::buttonColourId,juce::Colour(0xff2866c8));
        autoHint.setText(uiText("选中你写的旋律轨 → 自动生成五条伴奏轨；保留原音符，先试听再接受。"),juce::dontSendNotification);
        showAdvanced.onClick=[this] { resized(); };
        autoArrange.onClick=[this] { startAI(false,false,false,true); };
        analyzeHarmony.onClick=[this] { startAI(false,false,true); };
        arrangeStart.onValueChange=[this] { chordEditor.clear(); };
        arrangeLength.onChange=[this] { chordEditor.clear(); };
        model.setText(uiText("AI：待连接本地音乐模型 · 点击检查音乐模型"), juce::dontSendNotification);
        status.setText(uiText("打开原网页保存的工程 JSON，或导入 MIDI；双击下方网格添加音符，右键删除，拖动移动。"), juce::dontSendNotification);
        timelineTitle.setText(uiText("轨道时间线 · 点击轨道可切换"), juce::dontSendNotification);
        rollTitle.setText(uiText("音符编辑区 · 双击添加，右键删除，拖动后松开移动"), juce::dontSendNotification);
        tempoTitle.setText(uiText("速度 BPM"), juce::dontSendNotification);
        volumeTitle.setText(uiText("音量"), juce::dontSendNotification);
        panTitle.setText(uiText("声像"), juce::dontSendNotification);
        const juce::String names[] {uiText("钢琴"), uiText("电钢琴"), uiText("弦乐"), uiText("贝斯"), uiText("吉他"), uiText("长笛"), uiText("合成主音"), uiText("氛围"), uiText("鼓")};
        for (int i = 0; i < 9; ++i) instrument.addItem(names[i], i+1);
        tempo.setRange(20,300,1); tempo.setTextBoxStyle(juce::Slider::TextBoxLeft, false, 60, 24);
        volume.setRange(0,1,0.01); volume.setTextBoxStyle(juce::Slider::TextBoxLeft, false, 50, 24);
        pan.setRange(-1,1,0.01); pan.setTextBoxStyle(juce::Slider::TextBoxLeft, false, 50, 24);
        play.onClick = [this] { run([this] {
            player.setSource(nullptr);
            engine.load(history.score()); player.setSource(&engine);
            status.setText(uiText("正在播放已接受的原曲；AI建议请点击试听建议。"), juce::dontSendNotification);
        }); };
        stop.onClick = [this] { stopPlayback(); };
        checkAI.onClick = [this] { startAI(true); };
        continueAI.onClick = [this] { startAI(false); };
        arrangeAI.onClick = [this] { startAI(false,true); };
        previewAI.onClick = [this] { run([this] {
            if(ghostValid) {
                auto preview=studio::withNextNote(history.score(),ghostTrack,ghost,ghostResearch);
                player.setSource(nullptr); engine.load(preview); player.setSource(&engine);
                status.setText(uiText("试听原旋律与绿色预测音；尚未写入工程。"),juce::dontSendNotification); return;
            }
            if (!hasSuggestion) throw std::runtime_error("还没有可试听的预测");
            player.setSource(nullptr); engine.load(suggestion); player.setSource(&engine);
            status.setText(uiText("试听原曲与AI建议；新增声部尚未写入工程。"),juce::dontSendNotification);
        }); };
        acceptAI.onClick = [this] { run([this] {
            if(ghostValid) { acceptNote(); return; }
            if (!hasSuggestion) return;
            const bool wasAudio=audioDraft; stopPlayback(); const auto sourceId=autoMelodyId; history.commit(suggestion); clearAI(); restoreAutoSource(sourceId); refresh();
            if(wasAudio) { scheduleNote(); status.setText(uiText("已接受音频旋律，可编辑、保存工程或导出MIDI；正在预测下一个音。"),juce::dontSendNotification); return; }
            status.setText(uiText("AI建议已接受，可一次撤销；保存工程后保留这些声部。"),juce::dontSendNotification);
        }); };
        cancelAI.onClick = [this] { stopPlayback(); const auto sourceId=autoMelodyId; clearAI(); restoreAutoSource(sourceId); refresh(); status.setText(uiText("已取消建议或等待；原曲保留。"),juce::dontSendNotification); };
        undo.onClick = [this] { stopPlayback(); clearAI(); history.undo(); restoreHarmony(); refresh(); };
        redo.onClick = [this] { stopPlayback(); clearAI(); history.redo(); restoreHarmony(); refresh(); };
        add.onClick = [this] { run([this] {
            if (hasSuggestion || aiBusy) throw std::runtime_error("请先接受或取消AI建议");
            auto score = history.score(); studio::Track track;
            track.id = juce::Uuid().toString().toStdString(); track.name = uiText("声部 ").toStdString() + std::to_string(score.tracks.size()+1);
            invalidateNote(); score.tracks.push_back(track); history.commit(score); selected = static_cast<int>(score.tracks.size())-1; stopPlayback(); refresh();
        }); };
        trackChoice.onChange = [this] { invalidateNote(); selected = trackChoice.getSelectedId()-1; refresh(); };
        instrument.onChange = [this] { edit([this](studio::Score& s) {
            s.tracks[static_cast<size_t>(selected)].instrument = ids[static_cast<size_t>(instrument.getSelectedId()-1)];
        }); };
        mute.onClick = [this] { edit([this](studio::Score& s) { auto& t=s.tracks[static_cast<size_t>(selected)]; t.mute=!t.mute; }); };
        solo.onClick = [this] { edit([this](studio::Score& s) { auto& t=s.tracks[static_cast<size_t>(selected)]; t.solo=!t.solo; }); };
        tempo.onDragStart = volume.onDragStart = pan.onDragStart = [this] { stopPlayback(); };
        tempo.onDragEnd = [this] { edit([this](studio::Score& s) { s.tempo=tempo.getValue(); }); };
        volume.onDragEnd = [this] { edit([this](studio::Score& s) { s.tracks[static_cast<size_t>(selected)].volume=volume.getValue(); }); };
        pan.onDragEnd = [this] { edit([this](studio::Score& s) { s.tracks[static_cast<size_t>(selected)].pan=pan.getValue(); }); };
        open.onClick = [this] { choose(false, false); }; save.onClick = [this] { run([&] {
            if(hasSuggestion || aiBusy) throw std::runtime_error("请先接受或取消当前建议再保存");
            auto score=history.score(); score.chords=chordEditor.getText().trim().toStdString(); score.harmonyStartBar=static_cast<int>(arrangeStart.getValue()); score.harmonyBars=arrangeLength.getSelectedId(); score.harmonyGuidance=guideHarmony.getToggleState();
            if(juce::JSON::toString(studio::projectJson(score))!=juce::JSON::toString(studio::projectJson(history.score()))) { invalidateNote(); history.commit(score); }
            choose(true,false);
        }); };
        importAudio.onClick = [this] { chooseAudio(); };
        importMidi.onClick = [this] { choose(false, true); }; exportMidi.onClick = [this] { choose(true, true); };
        const auto error = device.initialiseWithDefaultDevices(0,2);
        if (error.isNotEmpty()) status.setText(uiText("音频设备未打开：") + error, juce::dontSendNotification);
        device.addAudioCallback(&player);
        refresh(); resized(); startTimerHz(30);
    }
    ~Studio() override { stopTimer(); player.setSource(nullptr); device.removeAudioCallback(&player); }
    void resized() override {
        auto bounds = getLocalBounds().reduced(18); title.setBounds(bounds.removeFromTop(30));
        auto row = bounds.removeFromTop(36);
        for (auto* b : {&open, &save, &importMidi, &importAudio, &exportMidi, &undo, &redo, &add}) b->setBounds(row.removeFromLeft(110).reduced(2));
        row = bounds.removeFromTop(36);
        play.setBounds(row.removeFromLeft(90)); stop.setBounds(row.removeFromLeft(90)); clock.setBounds(row.removeFromLeft(150));
        tempoTitle.setBounds(row.removeFromLeft(78)); tempo.setBounds(row.removeFromLeft(155)); model.setBounds(row);
        row = bounds.removeFromTop(36);
        trackChoice.setBounds(row.removeFromLeft(180).reduced(2)); instrument.setBounds(row.removeFromLeft(135).reduced(2));
        mute.setBounds(row.removeFromLeft(70).reduced(2)); solo.setBounds(row.removeFromLeft(70).reduced(2));
        volumeTitle.setBounds(row.removeFromLeft(42)); volume.setBounds(row.removeFromLeft(155)); panTitle.setBounds(row.removeFromLeft(42)); pan.setBounds(row.removeFromLeft(155));
        row=bounds.removeFromTop(32); noteCompletion.setBounds(row.removeFromLeft(430)); loopGuard.setBounds(row.removeFromLeft(210)); noteModel.setBounds(row.removeFromLeft(260));
        row=bounds.removeFromTop(32);policyEnabled.setBounds(row.removeFromLeft(140));policyKey.setBounds(row.removeFromLeft(190).reduced(2));policyLow.setBounds(row.removeFromLeft(125).reduced(2));policyHigh.setBounds(row.removeFromLeft(125).reduced(2));policyHorizontal.setBounds(row.removeFromLeft(155));policyClosing.setBounds(row.removeFromLeft(130));
        autoArrange.setVisible(showAdvanced.getToggleState()); autoHint.setVisible(showAdvanced.getToggleState());
        if(showAdvanced.getToggleState()) { row=bounds.removeFromTop(38); autoArrange.setBounds(row.removeFromLeft(220).reduced(2)); autoHint.setBounds(row); }
        row = bounds.removeFromTop(40);
        for(auto* button:{&checkAI,&previewAI,&acceptAI,&cancelAI}) button->setBounds(row.removeFromLeft(150).reduced(2));
        showAdvanced.setBounds(row.removeFromLeft(230));
        const bool advanced=showAdvanced.getToggleState();
        for(auto* control:std::initializer_list<juce::Component*>{&continueAI,&arrangeAI,&arrangeLabel,&useGuitar,&useBass,&useStrings,&useDrums,&arrangeStart,&arrangeLength,&analyzeHarmony,&guideHarmony,&chordEditor,&harmonyReport}) control->setVisible(advanced);
        if(advanced) {
            row=bounds.removeFromTop(36);continueAI.setBounds(row.removeFromLeft(150).reduced(2));arrangeAI.setBounds(row.removeFromLeft(150).reduced(2));
            row=bounds.removeFromTop(34); arrangeLabel.setBounds(row.removeFromLeft(145));
            for(auto* toggle:{&useGuitar,&useBass,&useStrings,&useDrums}) toggle->setBounds(row.removeFromLeft(85));
            arrangeStart.setBounds(row.removeFromLeft(155)); arrangeLength.setBounds(row.removeFromLeft(140));
            row=bounds.removeFromTop(34); analyzeHarmony.setBounds(row.removeFromLeft(110).reduced(2));
            guideHarmony.setBounds(row.removeFromLeft(105)); chordEditor.setBounds(row.reduced(2));
            harmonyReport.setBounds(bounds.removeFromTop(bounds.getHeight()<330 ? 36 : 66).reduced(2));
        }
        row=bounds.removeFromTop(34); loadFont.setBounds(row.removeFromLeft(110).reduced(2)); compareFont.setBounds(row.removeFromLeft(125).reduced(2)); roomSound.setBounds(row.removeFromLeft(95)); soundLabel.setBounds(row);
        status.setBounds(bounds.removeFromBottom(45));
        predictionEvidence.setBounds(bounds.removeFromBottom(bounds.getHeight()<230 ? 65 : 120).reduced(0,3));
        timelineTitle.setBounds(bounds.removeFromTop(26));
        timeline = bounds.removeFromTop(juce::jmin(220,juce::jmax(0,(bounds.getHeight()-100)/3))).reduced(0,8);
        rollTitle.setBounds(bounds.removeFromTop(26));
        roll = bounds.reduced(0,8); pianoKeys=roll.removeFromLeft(64); repaint();
    }
    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff101824));
        const auto& score = displayed();
        const double length = viewEndBeat();
        g.setColour(juce::Colour(0xff1a2a40)); g.fillRect(timeline); g.fillRect(roll);
        const int trackHeight = juce::jmax(12, timeline.getHeight()/static_cast<int>(score.tracks.size()));
        for (size_t i = 0; i < score.tracks.size(); ++i) {
            const auto& t = score.tracks[i];
            g.setColour(hasSuggestion && i>=history.score().tracks.size() ? juce::Colour(0xffffc366) : static_cast<int>(i)==selected ? juce::Colour(0xff93c2ff) : juce::Colours::grey);
            g.drawText(juce::String(t.name), timeline.getX()+3, timeline.getY()+static_cast<int>(i)*trackHeight, 120, trackHeight, juce::Justification::centredLeft);
            for (const auto& n : t.notes) {
                const auto x = timeline.getX()+130+static_cast<int>((timeline.getWidth()-135)*n.start/length);
                const auto w = juce::jmax(2,static_cast<int>((timeline.getWidth()-135)*n.duration/length));
                g.fillRect(x,timeline.getY()+static_cast<int>(i)*trackHeight+trackHeight/2,w,3);
            }
        }
        const int pitchRows=rollHighPitch-rollLowPitch+1;
        // Same integer row edges as the grid: all semitones remain aligned.
        g.setColour(juce::Colour(0xff080d14)); g.fillRect(pianoKeys);
        const char* pitchNames[]={"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
        for(int pitch=rollHighPitch;pitch>=rollLowPitch;--pitch) {
            const int row=rollHighPitch-pitch;
            const int y=roll.getY()+row*roll.getHeight()/pitchRows;
            const int bottom=roll.getY()+(row+1)*roll.getHeight()/pitchRows;
            const int pc=pitch%12;
            const bool black=pc==1 || pc==3 || pc==6 || pc==8 || pc==10;
            juce::Rectangle<int> key(pianoKeys.getX(),y,black ? 42 : pianoKeys.getWidth()-1,bottom-y);
            g.setColour(black ? juce::Colour(0xff202938) : juce::Colour(0xffe0e5eb));
            g.fillRect(key);
            g.setColour(juce::Colour(0xff697586)); g.drawHorizontalLine(bottom-1,static_cast<float>(key.getX()),static_cast<float>(key.getRight()));
            if((pc==0 && bottom-y>=6) || (bottom-y>=10 && !black) || bottom-y>=13) {
                g.setColour(black ? juce::Colours::white : juce::Colour(0xff202938));
                g.setFont(static_cast<float>(juce::jmin(11,bottom-y)));
                g.drawText(juce::String(pitchNames[pc])+juce::String(pitch/12-1),key.reduced(2,0),juce::Justification::centredRight);
            }
        }

        for (int i=0; i<=pitchRows; ++i) {
            const int y = roll.getY()+i*roll.getHeight()/pitchRows;
            g.setColour((rollHighPitch-i)%12==0 ? juce::Colour(0xff54708b) : juce::Colour(0xff26374b));
            g.drawHorizontalLine(y,static_cast<float>(roll.getX()),static_cast<float>(roll.getRight()));
        }
        for (int beat=0; beat<=static_cast<int>(length); ++beat) {
            const auto x = roll.getX()+static_cast<int>(beat*roll.getWidth()/length);
            g.setColour(std::fmod(beat,score.barBeats())<0.001 ? juce::Colour(0xff54708b) : juce::Colour(0xff26374b));
            g.drawVerticalLine(x,static_cast<float>(roll.getY()),static_cast<float>(roll.getBottom()));
        }
        g.setColour(juce::Colour(0xff65a6ff));
        const auto& visibleNotes=score.tracks[static_cast<size_t>(selected)].notes;
        for (size_t i=0;i<visibleNotes.size();++i) {
            const bool addedTrack=static_cast<size_t>(selected)>=history.score().tracks.size();
            g.setColour(hasSuggestion && (addedTrack || i>=history.score().tracks[static_cast<size_t>(selected)].notes.size()) ? juce::Colour(0xffffc366) : juce::Colour(0xff65a6ff));
            g.fillRect(noteRect(visibleNotes[i]));
        }
        if (ghostValid) { g.setColour(juce::Colour(0x887fddc4)); g.fillRect(noteRect(ghost)); }
        if (engine.isPlaying()) {
            g.setColour(juce::Colours::coral);
            g.drawVerticalLine(roll.getX()+static_cast<int>(engine.beat()*roll.getWidth()/length), static_cast<float>(roll.getY()), static_cast<float>(roll.getBottom()));
        }
    }
    bool keyPressed(const juce::KeyPress& key) override {
        if(key.getKeyCode()==juce::KeyPress::escapeKey) { stopPlayback(); if(hasSuggestion || aiBusy) { clearAI(); refresh(); } else invalidateNote(); repaint(); return true; }
        if(key.getKeyCode()==juce::KeyPress::tabKey && ghostValid) {
            acceptNote();
            return true;
        }
        return false;
    }
    void mouseDoubleClick(const juce::MouseEvent& e) override {
        if (!roll.contains(e.getPosition())) return;
        const auto n=pointNote(e.getPosition());
        edit([&](studio::Score& s) { s.tracks[static_cast<size_t>(selected)].notes.push_back(n); });
    }
    void mouseDown(const juce::MouseEvent& e) override {
        grabKeyboardFocus();
        dragIndex = -1;
        if (timeline.contains(e.getPosition())) {
            const int height = juce::jmax(12,timeline.getHeight()/static_cast<int>(displayed().tracks.size()));
            invalidateNote(); selected = juce::jlimit(0,static_cast<int>(displayed().tracks.size())-1,(e.y-timeline.getY())/height); refresh(); return;
        }
        if (hasSuggestion || aiBusy) { status.setText(uiText("请先接受或取消AI建议再编辑音符。"),juce::dontSendNotification); return; }
        const auto& notes = history.score().tracks[static_cast<size_t>(selected)].notes;
        for (size_t i=0; i<notes.size(); ++i) if (noteRect(notes[i]).contains(e.getPosition())) {
            if (e.mods.isPopupMenu()) { edit([&](studio::Score& s) { auto& v=s.tracks[static_cast<size_t>(selected)].notes; v.erase(v.begin()+static_cast<int>(i)); }); return; }
            dragIndex = static_cast<int>(i); dragScore = history.score(); stopPlayback(); break;
        }
    }
    void mouseUp(const juce::MouseEvent& e) override {
        const int index=dragIndex;dragIndex=-1;
        if (index<0 || e.getDistanceFromDragStart()<4 || hasSuggestion || aiBusy) return;
        const auto moved=pointNote(e.getPosition());
        invalidateNote();
        if(selected<0 || static_cast<size_t>(selected)>=dragScore.tracks.size() || static_cast<size_t>(index)>=dragScore.tracks[static_cast<size_t>(selected)].notes.size()) return;
        run([&] { const auto n=moved; auto& target=dragScore.tracks[static_cast<size_t>(selected)].notes[static_cast<size_t>(index)];
            target.start=n.start; target.pitch=n.pitch; history.commit(dragScore); refresh(); scheduleNote(); });
    }
private:
    const studio::Score& displayed() const { return hasSuggestion ? suggestion : history.score(); }
    void clearAI() { invalidateNote(); ++jobSerial; ai.cancel(); aiBusy=false; hasSuggestion=false; dragIndex=-1; autoMelodyId.clear(); audioDraft=false; }
    void startAI(bool health, bool accompany=false, bool analyze=false, bool automatic=false) { run([&] {
        invalidateNote();
        accompany=accompany || automatic;
        if (hasSuggestion || aiBusy) throw std::runtime_error("请先接受或取消当前AI建议");
        dragIndex=-1;
        const auto source=history.score();
        const auto id=source.tracks[static_cast<size_t>(selected)].id;
        if (!health && source.tracks[static_cast<size_t>(selected)].notes.empty()) throw std::runtime_error(automatic ? "先选中有音符的旋律轨，再点自动配器" : "先双击网格写入音符或导入MIDI，再点击AI续写");
        juce::var payload(new juce::DynamicObject());
        payload.getDynamicObject()->setProperty("project",studio::projectJson(source));
        payload.getDynamicObject()->setProperty("selected_track_id",juce::String(id));
        payload.getDynamicObject()->setProperty("bars",1);
        payload.getDynamicObject()->setProperty("seed",automatic ? 47+arrangeVariation++ : 42+variation++);
        std::vector<std::string> requested;
        if(useGuitar.getToggleState()) requested.push_back("guitar");
        if(useBass.getToggleState()) requested.push_back("bass");
        if(useStrings.getToggleState()) requested.push_back("strings");
        if(useDrums.getToggleState()) requested.push_back("drums");
        double arrangeFrom=(arrangeStart.getValue()-1)*source.barBeats();
        double arrangeTo=arrangeFrom+arrangeLength.getSelectedId()*source.barBeats();
        if(automatic) {
            const auto& melody=source.tracks[static_cast<size_t>(selected)];
            if(source.numerator!=4 || source.denominator!=4 || melody.instrument=="drums") throw std::runtime_error("请选中4/4拍工程中有音符的旋律乐器轨");
            double first=melody.notes.front().start,last=0;
            for(const auto& note:melody.notes) { first=std::min(first,note.start);last=std::max(last,note.start+note.duration); }
            arrangeFrom=std::floor(first/4)*4; arrangeTo=std::ceil((last-1e-8)/4)*4;
            if(arrangeTo-arrangeFrom>64 || melody.notes.size()>256) throw std::runtime_error("自动配器目前支持最长16小节、256个旋律音符");
            if(source.tracks.size()+5>16) throw std::runtime_error("自动配器会新增5轨；请将原工程控制在11轨以内");
            requested={"epiano","bass","drums","guitar","pad"};
        }
        if(accompany || analyze) {
            if(requested.empty() && !analyze) throw std::runtime_error("请先勾选至少一种编配乐器");
            if(requested.empty()) requested.push_back("guitar");
            juce::Array<juce::var> instruments;
            for(const auto& name:requested) instruments.add(juce::String(name));
            payload.getDynamicObject()->setProperty("task",automatic ? "arrange_melody" : analyze ? "analyze_harmony" : "accompany");
            payload.getDynamicObject()->setProperty("harmony_guidance",automatic ? false : guideHarmony.getToggleState());
            if(!automatic && !analyze && chordEditor.getText().trim().isNotEmpty()) {
                const auto names=juce::StringArray::fromTokens(chordEditor.getText(),"|","");
                if(names.size()!=arrangeLength.getSelectedId()) throw std::runtime_error("每小节一个和弦，以 | 分隔，数量须与编配小节数一致");
                juce::Array<juce::var> chords; for(const auto& name:names) chords.add(name.trim());
                payload.getDynamicObject()->setProperty("chords",chords);
            }
            payload.getDynamicObject()->setProperty("instruments",instruments);
            payload.getDynamicObject()->setProperty("start_bar",static_cast<int>(arrangeStart.getValue()));
            payload.getDynamicObject()->setProperty("bars",arrangeLength.getSelectedId());
        }
        const auto serial=++jobSerial;
        juce::Component::SafePointer<Studio> safe(this);
        const bool started=ai.request(payload,health,[safe,source,id,serial,health,accompany,analyze,automatic,requested,arrangeFrom,arrangeTo](juce::var response,juce::String error) {
            if (!safe || safe->jobSerial!=serial) return;
            safe->aiBusy=false;
            safe->run([&] {
                if(error.isNotEmpty()) { safe->status.setText(error,juce::dontSendNotification); safe->refresh(); return; }
                if(analyze) {
                    if(response["kind"].toString()!="harmony" || !response["harmony"].isObject()) throw std::runtime_error("和声服务版本不符，请重启新版多乐器AI服务");
                    safe->showHarmony(response["harmony"]);
                    safe->status.setText(uiText("和声方案已分析，可修改和弦后再编配；候选分数不是概率。"),juce::dontSendNotification);
                    return;
                }
                const auto info=health ? response : response["model"];
                if(health) safe->phraseContinuation=info["model"].toString()=="aria-medium-gen";
                if(!info.isObject() || !static_cast<bool>(info["ready"]) || info["sha256"].toString().length()!=64 ||
                   (!studio::verifiedResearchModel(info) && !studio::verifiedMotifModel(info) && info["model"].toString()!="interval-note-gru-v2" && info["model"].toString()!="aria-medium-gen" && info["model"].toString()!="midi-model-tv2o-medium" && (info["model"].toString()!="music-event-transformer" || static_cast<int>(info["trained_steps"])<=0)))
                    throw std::runtime_error("服务没有提供有效音乐权重标识，未接受生成结果");
                safe->model.setText(info["model"].toString()+uiText(" · 权重 ")+info["sha256"].toString().substring(0,8),juce::dontSendNotification);
                const auto multi=response["multitrack"];
                const bool multiReady=multi.isObject() && static_cast<bool>(multi["ready"]) && multi["model"].toString()=="midi-model-tv2o-medium" && multi["sha256"].toString().length()==64;
                if(health && multiReady) safe->model.setText(uiText("单音 + 多乐器 · ")+multi["device"].toString()+uiText(" · ")+multi["sha256"].toString().substring(0,8),juce::dontSendNotification);
                if(health && studio::verifiedMotifModel(info)) {
                    safe->loopGuard.setToggleState(false,juce::dontSendNotification);safe->loopGuard.setEnabled(false);safe->loopGuard.setButtonText(uiText("模型预测重复长度"));
                    safe->policyEnabled.setToggleState(false,juce::dontSendNotification);safe->policyEnabled.setEnabled(false);
                }
                if(health) { safe->status.setText(static_cast<int>(response["next_note_protocol"])>=2 ? uiText("单音预测服务已连接；双击写音符，Tab或按钮接受，Esc取消。") : uiText("当前服务未声明单音预测协议；请重启更新后的“启动音符补全AI.command”。"),juce::dontSendNotification); safe->scheduleNote(); }
                else {
                    if(automatic && response["arrangement_mode"].toString()!="selected_melody_full_band") throw std::runtime_error("音乐服务版本不符，请关闭旧AI终端并重新启动多乐器AI");
                    safe->suggestion=accompany ? studio::applyAccompaniment(source,id,response,arrangeFrom,arrangeTo,requested) : studio::applySuggestion(source,id,response);
                    if(accompany && response["harmony"].isObject()) {
                        safe->showHarmony(response["harmony"]);
                        safe->suggestion.chords=safe->chordEditor.getText().toStdString();
                        safe->suggestion.harmonyStartBar=static_cast<int>(arrangeFrom/4)+1;safe->suggestion.harmonyBars=static_cast<int>((arrangeTo-arrangeFrom)/4);safe->suggestion.harmonyGuidance=safe->guideHarmony.getToggleState();
                    }
                    safe->autoMelodyId=automatic ? id : std::string();
                    safe->hasSuggestion=true;
                    if(accompany && !automatic) safe->selected=static_cast<int>(source.tracks.size());
                    safe->status.setText((automatic ? uiText("已按原旋律自动配器：新增电钢琴、低音、鼓、吉他、铺底，原音符保留。服务耗时 ") : accompany ? uiText("多乐器建议已生成，新增金色声部尚未接受。服务耗时 ") : uiText("续写建议已生成，金色音符尚未接受。服务耗时 "))+response["request_ms"].toString()+uiText(" ms；请试听后接受或取消。"),juce::dontSendNotification);
                }
                safe->refresh();
            });
            safe->refresh();
        });
        if (!started) throw std::runtime_error("上一次本地请求正在结束，请稍等后再试");
        aiBusy=true; refresh();
        status.setText(health ? uiText("正在连接音乐模型…") : analyze ? uiText("正在分析整段旋律与候选和弦…") : automatic ? uiText("正在准备五声部编配；首次可能下载约468MB模型，已有缓存会复用；原旋律保留…") : accompany ? uiText("正在编配；首次可能下载约468MB独立模型，已有缓存会复用；原旋律保留…") : uiText("音乐模型正在续写，原曲保留；此功能是短句生成，不是实时下一音符预测。"),juce::dontSendNotification);
    }); }
    void restoreAutoSource(const std::string& id) {
        if(id.empty()) return;
        const auto& tracks=history.score().tracks;
        for(size_t i=0;i<tracks.size();++i) if(tracks[i].id==id) {selected=static_cast<int>(i);break;}
    }
    void restoreHarmony() {
        const auto& score=history.score();
        arrangeStart.setValue(score.harmonyStartBar,juce::dontSendNotification);
        arrangeLength.setSelectedId(score.harmonyBars,juce::dontSendNotification);
        guideHarmony.setToggleState(score.harmonyGuidance,juce::dontSendNotification);
        chordEditor.setText(uiText(score.chords.c_str()),false);
    }
    void showHarmony(const juce::var& plan) {
        juce::StringArray chords;
        if(auto* values=plan["chords"].getArray()) for(const auto& value:*values) chords.add(value.toString());
        chordEditor.setText(chords.joinIntoString(" | "),false);
        juce::String report=uiText("估计调性：")+plan["key"].toString()+(static_cast<bool>(plan["key_ambiguous"]) ? uiText("（有歧义）") : juce::String())+uiText("；依据：时值、重拍、调内音、声部连接；不是学习到的和弦概率。\n");
        if(auto* bars=plan["bars"].getArray()) for(const auto& bar:*bars) {
            report+=uiText("第")+bar["bar"].toString()+uiText("小节 ")+bar["chord"].toString()+uiText("；旋律权重 ");
            if(auto* evidence=bar["evidence"].getArray()) for(const auto& value:*evidence) report+=value["pitch_class"].toString()+":"+value["weight"].toString()+" ";
            report+=uiText("；备选 ");
            if(auto* candidates=bar["candidates"].getArray()) for(const auto& value:*candidates) report+=value["chord"].toString()+"("+value["score"].toString()+") ";
            report+="\n";
        }
        harmonyReport.setText(report,false);
    }
    template<class F> void run(F action) { try { action(); } catch(const std::exception& error) { status.setText(juce::String::fromUTF8(error.what()),juce::dontSendNotification); } }
    void updateSuggestionButtons() {
        previewAI.setEnabled(hasSuggestion || ghostValid);
        acceptAI.setEnabled(hasSuggestion || ghostValid);
        cancelAI.setEnabled(hasSuggestion || aiBusy || ghostValid || noteDue>0 || noteBusy);
    }
    void acceptNote() { run([&] {
        if(!ghostValid || ghostTrack!=history.score().tracks[static_cast<size_t>(selected)].id) return;
        const auto accepted=studio::withNextNote(history.score(),ghostTrack,ghost,ghostResearch);
        stopPlayback(); invalidateNote(); history.commit(accepted); refresh(); scheduleNote();
        status.setText(uiText("已接受一个预测音符，可撤销；正在预测下一个。"),juce::dontSendNotification);
        grabKeyboardFocus();
    }); }
    void invalidateNote() { ++noteSerial; noteRequestSerial=-1; noteClient.cancel(); noteBusy=false; ghostValid=false; ghostTrack.clear(); noteDue=0; updateSuggestionButtons();
        predictionEvidence.setText(uiText("预测依据：当前无有效预测；写入音符后更新。"),false);
    }
    void scheduleNote() {
        if(noteCompletion.getToggleState() && !aiBusy && !hasSuggestion)
            noteDue=(noteEditStarted=juce::Time::getMillisecondCounterHiRes())+100;
        updateSuggestionButtons();
    }
    void requestNote() {
        if(aiBusy || hasSuggestion || !noteCompletion.getToggleState()) return;
        const auto& track=history.score().tracks[static_cast<size_t>(selected)];
        if(track.notes.empty() || track.instrument=="drums") return;
        auto* object=new juce::DynamicObject();
        object->setProperty("task","next_note");
        const bool learned=noteModel.getSelectedId()==1, research=noteModel.getSelectedId()>=3;
        const std::string expectedModel=research ? studio::researchProfile(noteModel.getSelectedId()) : learned ? "lightweight-note" : "midi-model-tv2o-medium";
        object->setProperty("note_model",juce::String(research ? expectedModel : learned ? "interval" : "legacy"));
        if(!learned && !research) status.setText(uiText("原模型正在预测；首次选择需载入缓存权重…"),juce::dontSendNotification);
        object->setProperty("loop_guard",!research && loopGuard.getToggleState());
        auto* policy=new juce::DynamicObject();
        policy->setProperty("enabled",!research && policyEnabled.getToggleState());policy->setProperty("low",policyLow.getSelectedId()-1);policy->setProperty("high",policyHigh.getSelectedId()-1);
        const int key=policyKey.getSelectedId()-2;
        policy->setProperty("tonic",key<0 ? juce::var() : juce::var(key/2));policy->setProperty("mode",key>=0 && key%2 ? "minor" : "major");
        policy->setProperty("horizontal",policyHorizontal.getToggleState());policy->setProperty("closing",policyClosing.getToggleState());
        object->setProperty("melody_policy",juce::var(policy));
        object->setProperty("project",studio::projectJson(history.score()));
        object->setProperty("selected_track_id",juce::String(track.id));
        const auto serial=noteSerial; const auto trackId=track.id;
        const auto sourceSnapshot=juce::JSON::toString(studio::projectJson(history.score()));
        const double sent=juce::Time::getMillisecondCounterHiRes(), edited=noteEditStarted;
        juce::Component::SafePointer<Studio> safe(this);
        noteBusy=true; noteRequestSerial=serial; updateSuggestionButtons();
        if(!noteClient.request(juce::var(object),false,[safe,serial,trackId,sent,edited,sourceSnapshot,expectedModel](juce::var result,juce::String error) {
            if(!safe || safe->noteRequestSerial!=serial) return;
            safe->noteBusy=false; safe->updateSuggestionButtons();
            if(serial!=safe->noteSerial || safe->history.score().tracks[static_cast<size_t>(safe->selected)].id!=trackId || juce::JSON::toString(studio::projectJson(safe->history.score()))!=sourceSnapshot) return;
            if(error.isNotEmpty()) { safe->status.setText(uiText("单音符补全：")+error,juce::dontSendNotification); return; }
            const bool motif=studio::verifiedMotifModel(result["model"]), research=studio::verifiedResearchModel(result["model"]);
            if(!motif && !research && safe->policyEnabled.getToggleState() && !static_cast<bool>(result["explanation"]["melody_policy"]["enabled"])) {
                safe->status.setText(uiText("服务未确认旋律条件生效，预测已拒绝；需重启本次更新后的AI服务。"),juce::dontSendNotification);return;
            }
            studio::Note candidate;
            try { candidate=studio::readNextNote(safe->history.score(),trackId,result,expectedModel); }
            catch(const std::exception& e) { safe->status.setText(uiText("预测未接受：")+juce::String::fromUTF8(e.what()),juce::dontSendNotification); return; }
            safe->model.setText((research ? result["model"]["model"].toString()+uiText(" · ") : motif ? uiText("动机单音模型 · ") : expectedModel=="lightweight-note" ? uiText("旧版单音模型 · ") : uiText("原模型 · "))+result["model"]["sha256"].toString().substring(0,8),juce::dontSendNotification);
            if(motif || research) { safe->loopGuard.setToggleState(false,juce::dontSendNotification); safe->policyEnabled.setToggleState(false,juce::dontSendNotification); }
            safe->loopGuard.setEnabled(!motif && !research);safe->policyEnabled.setEnabled(!motif && !research);safe->loopGuard.setButtonText(research ? uiText("研究原始输出") : motif ? uiText("模型预测重复长度") : uiText("同音保护（最多4次）"));
            if(!motif && !research && safe->loopGuard.getToggleState() && !static_cast<bool>(result["explanation"]["loop_guard"]["enabled"])) {
                safe->status.setText(uiText("当前服务不支持同音保护，请重启更新后的音符补全服务。"),juce::dontSendNotification); return;
            }
            safe->ghostResearch=research; safe->ghost=candidate; safe->ghostTrack=trackId; safe->ghostValid=true; safe->refresh();
            const auto explanation=result["explanation"];
            if(explanation.isObject()) {
                auto pitchName=[](int pitch) { const char* names[]={"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"}; return juce::String(names[juce::jlimit(0,127,pitch)%12])+juce::String(pitch/12-1); };
                juce::String text=uiText("依据：当前轨道最近 ")+result["context_notes"].toString()+uiText(" 个音；末尾音符：");
                if(auto* pitches=explanation["context_pitches"].getArray())
                    for(int i=juce::jmax(0,pitches->size()-8);i<pitches->size();++i) text+=pitchName(static_cast<int>((*pitches)[i]))+" ";
                if(research) {
                    text+=uiText("\n研究模型原始概率（非审美分）：");
                    if(auto* candidates=explanation["pitch_candidates"].getArray())for(const auto& item:*candidates)text+=pitchName(static_cast<int>(item["pitch"]))+" "+juce::String(static_cast<double>(item["probability"])*100,1)+"%  ";
                    text+=uiText("\n完整轨道上下文；原始音高与时间，力度沿用末音。循环问题尚未解决。");
                    if(static_cast<bool>(explanation["timing_overlap"]))text+=uiText("\n此建议与前音重叠：模型原始输出，可取消；未移动或缩短音符。");
                    const auto mode=explanation["backend_mode"].toString();
                    text+=uiText("\n推理：")+(mode=="unchanged_context" ? uiText("相同输入缓存，不能当作新推理耗时") : mode=="appended_context" ? uiText("新增音符增量推理") : uiText("完整上下文重算"));
                } else if(motif) {
                    const auto plan=explanation["motif_plan"];
                    text+=uiText("\n模型动机：")+plan["period"].toString()+uiText("音；预测总长度 ")+plan["total_length"].toString()+uiText("音，已接受 ")+plan["observed_age"].toString()+uiText("音。");
                    text+=uiText("\n持续长度从学习分布中一次选定，每次只建议一个音；无固定重复次数上限。");
                } else {
                text+=static_cast<bool>(explanation["pitch_context_only"]) ? uiText("\n音高候选（依据前文音符计算的模型概率）：") : uiText("\n音高候选（已选定起始时间等条件下的模型概率）：");
                if(auto* candidates=explanation["pitch_candidates"].getArray()) for(const auto& item:*candidates)
                    text+=pitchName(static_cast<int>(item["pitch"]))+" "+juce::String(static_cast<double>(item["probability"])*100,1)+"%   ";
                const auto repeat=explanation["repetition"];
                text+=static_cast<double>(repeat["penalty_logits"])>0 ? uiText("\n连续同音已达2次，同音排序分减3（程序规则）；调整后权重：") : uiText("\n未触发连续同音降权；排序权重：");
                if(auto* candidates=explanation["ranked_candidates"].getArray()) for(const auto& item:*candidates)
                    text+=pitchName(static_cast<int>(item["pitch"]))+" "+juce::String(static_cast<double>(item["weight"])*100,1)+"%   ";
                const auto guard=explanation["loop_guard"];
                if(static_cast<bool>(guard["enabled"]))
                    text+=static_cast<bool>(guard["triggered"]) ? uiText("\n同音保护已触发：连续同音达到4次，改选其余合法候选（程序规则，可关闭）。") : uiText("\n同音保护已开启：允许最多4个连续同音，达到上限后改选其他合法候选。");
                else text+=uiText("\n同音保护已关闭，允许不限次数重复。");
                text+=uiText("\n休止≤2拍，时长≤4拍。原始模型概率保持不变；排序权重不是审美分或准确率。");
                const auto policy=explanation["melody_policy"];
                if(policy.isObject()) {
                    const auto stats=policy["stats"];
                    text+=uiText("\n横向统计（末尾最多64音，非审美分）：同音 ")+(stats["same_pitch_rate"].isVoid() ? juce::String("—") : juce::String(static_cast<double>(stats["same_pitch_rate"])*100,1)+"%")+uiText("；小二度 ")+(stats["semitone_rate"].isVoid() ? juce::String("—") : juce::String(static_cast<double>(stats["semitone_rate"])*100,1)+"%")+uiText("；最长同音 ")+stats["longest_same_pitch_run"].toString()+uiText("；重复三音程模式计数 ")+stats["repeated_three_interval_patterns"].toString();
                    text+=static_cast<bool>(policy["enabled"]) ? uiText("\n当前规则影响：") : uiText("\n旋律条件已关闭。");
                    if(auto* reasons=policy["chosen_reasons"].getArray()) {
                        if(reasons->isEmpty() && static_cast<bool>(policy["enabled"]))text+=uiText("所选音在指定音域内，无额外软加减分。");
                        for(const auto& reason:*reasons)text+=reason["reason"].toString()+" ("+reason["logit_delta"].toString()+")；";
                    }
                    if(static_cast<bool>(policy["changed_from_raw"])) {
                        text+=uiText("\n原始首选 ")+pitchName(static_cast<int>(policy["original_best_pitch"]))+uiText(" 受到：");
                        if(auto* reasons=policy["original_best_reasons"].getArray())for(const auto& reason:*reasons)text+=reason["reason"].toString()+uiText("；");
                    }
                    text+=uiText("未提供和声，未作和声合法性判断。");
                } else if(safe->policyEnabled.getToggleState()) text+=uiText("\n服务未返回旋律条件，请重启更新后的服务；当前规则未确认生效。");
                }
                safe->predictionEvidence.setText(text,false);
            } else safe->predictionEvidence.setText(uiText("服务未返回预测依据，请重启更新后的“启动音符补全AI.command”。"),false);
            safe->status.setText(uiText("下一个音符 · Tab接受 / Esc取消 · 编辑至建议就绪 ")+juce::String(juce::Time::getMillisecondCounterHiRes()-edited,0)+uiText(" ms（含100ms等待；屏幕呈现另需一帧）· 请求 ")+juce::String(juce::Time::getMillisecondCounterHiRes()-sent,0)+" ms",juce::dontSendNotification);
            safe->repaint();
        })) { noteBusy=false; scheduleNote(); }
    }
    template<class F> void edit(F action) { run([&] {
        if(hasSuggestion || aiBusy) throw std::runtime_error("请先接受或取消AI建议");
        invalidateNote(); stopPlayback(); auto score=history.score(); action(score); history.commit(score); refresh(); scheduleNote();
    }); }
    void stopPlayback() { player.setSource(nullptr); repaint(); }
    void timerCallback() override {
        if(noteDue>0 && juce::Time::getMillisecondCounterHiRes()>=noteDue && !noteBusy) { noteDue=0; requestNote(); }
        clock.setText(juce::String(engine.beat(),2)+uiText(" 拍"),juce::dontSendNotification); repaint(); }
    void refresh() {
        updateSuggestionButtons();
        importAudio.setEnabled(!hasSuggestion && !aiBusy); continueAI.setEnabled(phraseContinuation && !hasSuggestion && !aiBusy); checkAI.setEnabled(!hasSuggestion && !aiBusy);
        arrangeAI.setEnabled(!hasSuggestion && !aiBusy); autoArrange.setEnabled(!hasSuggestion && !aiBusy); analyzeHarmony.setEnabled(!hasSuggestion && !aiBusy);
        chordEditor.setEnabled(!hasSuggestion && !aiBusy); guideHarmony.setEnabled(!hasSuggestion && !aiBusy);
        for(auto* control:std::initializer_list<juce::Component*>{&instrument,&tempo,&volume,&pan,&mute,&solo,&arrangeStart,&arrangeLength,&useGuitar,&useBass,&useStrings,&useDrums}) control->setEnabled(!hasSuggestion && !aiBusy);
        const auto& shown=displayed();
        selected=juce::jlimit(0,static_cast<int>(shown.tracks.size())-1,selected);
        trackChoice.clear(juce::dontSendNotification);
        for(size_t i=0;i<shown.tracks.size();++i) trackChoice.addItem(juce::String(shown.tracks[i].name),static_cast<int>(i)+1);
        trackChoice.setSelectedId(selected+1,juce::dontSendNotification);
        const auto& t=shown.tracks[static_cast<size_t>(selected)];
        rollLowPitch=36;rollHighPitch=84;
        if(ghostValid) { rollLowPitch=std::min(rollLowPitch,std::max(0,ghost.pitch-1)); rollHighPitch=std::max(rollHighPitch,std::min(127,ghost.pitch+1)); }
        for(const auto& note:t.notes) {
            if(note.pitch<rollLowPitch) rollLowPitch=std::max(0,note.pitch-1);
            if(note.pitch>rollHighPitch) rollHighPitch=std::min(127,note.pitch+1);
        }
        const auto found=std::find(ids.begin(),ids.end(),t.instrument);
        instrument.setSelectedId(static_cast<int>(std::distance(ids.begin(),found))+1,juce::dontSendNotification);
        tempo.setValue(history.score().tempo,juce::dontSendNotification); volume.setValue(t.volume,juce::dontSendNotification); pan.setValue(t.pan,juce::dontSendNotification);
        mute.setToggleState(t.mute,juce::dontSendNotification); solo.setToggleState(t.solo,juce::dontSendNotification); repaint();
    }
    double viewEndBeat() const { return ghostValid ? std::max(displayed().endBeat(),ghost.start+ghost.duration) : displayed().endBeat(); }
    juce::Rectangle<int> noteRect(const studio::Note& n) const {
        const double length=viewEndBeat();
        const int rows=rollHighPitch-rollLowPitch+1;
        return {roll.getX()+static_cast<int>(n.start/length*roll.getWidth()), roll.getY()+static_cast<int>((rollHighPitch-n.pitch)*roll.getHeight()/static_cast<double>(rows)),
            juce::jmax(3,static_cast<int>(n.duration/length*roll.getWidth())),juce::jmax(3,roll.getHeight()/rows)};
    }
    studio::Note pointNote(juce::Point<int> p) const {
        const double start=std::floor(juce::jlimit(0.0,0.999,(p.x-roll.getX())/static_cast<double>(roll.getWidth()))*viewEndBeat()*2)/2;
        return {juce::jlimit(rollLowPitch,rollHighPitch,rollHighPitch-static_cast<int>((p.y-roll.getY())*(rollHighPitch-rollLowPitch+1.0)/roll.getHeight())),start,0.5,80};
    }
    void chooseAudio() { run([this] {
        if(hasSuggestion || aiBusy) throw std::runtime_error("请先接受或取消当前建议");
        if(history.score().tracks.size()>=16) throw std::runtime_error("最多16轨，请先为音频旋律腾出一轨");
        chooser=std::make_unique<juce::FileChooser>(uiText("选择音频，提取单声部旋律草稿"),juce::File(),"*");
        juce::Component::SafePointer<Studio> safe(this);
        chooser->launchAsync(juce::FileBrowserComponent::openMode|juce::FileBrowserComponent::canSelectFiles,[safe](const juce::FileChooser& c) {
            if(!safe || c.getResult()==juce::File()) return;
            safe->run([&] { safe->showAudioOptions(c.getResult()); });
        });
    }); }
    void showAudioOptions(const juce::File& file) {
        if(hasSuggestion || aiBusy) throw std::runtime_error("请先接受或取消当前建议");
        if(history.score().tracks.size()>=16) throw std::runtime_error("最多16轨，请先为音频旋律腾出一轨");
        const auto ext=file.getFileExtension().toLowerCase();
        if(ext!=".wav" && ext!=".mp3" && ext!=".flac" && ext!=".aiff" && ext!=".aif")
            throw std::runtime_error("请选择 MP3、WAV、FLAC 或 AIFF 音频；MIDI 请用“导入文件”");
        juce::FileInputStream input(file);
        if(!file.existsAsFile() || !input.openedOk() || file.getSize()<=0)
            throw std::runtime_error("音频尚不可读取；若文件下方显示Error，请先在Finder下载到本机，再选择本地副本");
        juce::Component::SafePointer<Studio> safe(this);
        safe->audioOptions=std::make_unique<juce::AlertWindow>(uiText("音频转旋律"),uiText("本机处理，不上传音频。建议清晰独奏或哼唱；完整混音可能选到伴奏。按当前工程BPM换算，不自动识别速度。结果先试听，接受后可编辑。"),juce::MessageBoxIconType::InfoIcon);
        safe->audioOptions->addTextEditor("start","0",uiText("从第几秒开始"));
        safe->audioOptions->addTextEditor("duration","30",uiText("提取多少秒（0.1–120）"));
        safe->audioOptions->addButton(uiText("开始提取"),1);safe->audioOptions->addButton(uiText("取消"),0);
        safe->audioOptions->enterModalState(true,juce::ModalCallbackFunction::create([safe,file](int result) {
            if(!safe || result!=1) return;
            safe->run([&] {
                const auto a=safe->audioOptions->getTextEditorContents("start").trim(),b=safe->audioOptions->getTextEditorContents("duration").trim();
                const auto valid=[](const juce::String& t) { return t.isNotEmpty() && t.containsOnly("0123456789.") && t.retainCharacters(".").length()<=1 && t!="."; };
                if(!valid(a) || !valid(b)) throw std::runtime_error("请输入有效的起始秒数和时长");
                safe->transcribeAudio(file,a.getDoubleValue(),b.getDoubleValue());
            });
        }),false);
    }
    void transcribeAudio(const juce::File& file,double start,double seconds) {
        if(hasSuggestion || aiBusy) throw std::runtime_error("请先接受或取消当前建议");
        if(start<0 || seconds<.1 || seconds>120) throw std::runtime_error("时长须为0.1–120秒，起始位置不能为负数");
        stopPlayback(); invalidateNote();
        auto* object=new juce::DynamicObject();
        object->setProperty("task","transcribe_audio");object->setProperty("audio_path",file.getFullPathName());
        object->setProperty("clip_start_seconds",start);object->setProperty("clip_duration_seconds",seconds);
        const auto source=history.score();
        object->setProperty("tempo",source.tempo);object->setProperty("numerator",source.numerator);object->setProperty("denominator",source.denominator);
        const int serial=++jobSerial;juce::Component::SafePointer<Studio> safe(this);
        if(!ai.request(juce::var(object),false,[safe,source,serial](juce::var response,juce::String error) {
            if(!safe || serial!=safe->jobSerial) return;
            safe->aiBusy=false;
            safe->run([&] {
                if(error.isNotEmpty()) throw std::runtime_error(error.toStdString());
                const auto id=juce::Uuid().toString().toStdString();
                safe->suggestion=studio::readAudioMelody(source,response,id);
                safe->audioDraft=true;safe->autoMelodyId=id;safe->hasSuggestion=true;
                safe->selected=static_cast<int>(source.tracks.size());
                safe->predictionEvidence.setText(uiText("音频旋律草稿：")+response["warning"].toString()+uiText("\n实际片段秒数：")+response["clip_duration_seconds"].toString(),false);
                safe->status.setText(uiText("旋律已提取：请试听后接受；接受后可修改音符并继续预测。"),juce::dontSendNotification);
            });safe->refresh();
        })) throw std::runtime_error("上次请求正在结束，请稍后重试");
        aiBusy=true;refresh();status.setText(uiText("正在本机提取旋律…可取消；原工程保留。此过程不是500毫秒实时预测。"),juce::dontSendNotification);
    }
    void choose(bool writing, bool midi) {
        // Import accepts audio as well as MIDI. Do not ask macOS to infer UTIs
        // from extensions: readable MP3s must remain selectable regardless of metadata.
        chooser=std::make_unique<juce::FileChooser>(writing ? uiText("保存") : midi ? uiText("导入 MIDI / 音频") : uiText("打开工程"),juce::File(),midi ? (writing ? "*.mid" : "*") : "*.json");
        auto flags=writing ? juce::FileBrowserComponent::saveMode|juce::FileBrowserComponent::warnAboutOverwriting : juce::FileBrowserComponent::openMode;
        juce::Component::SafePointer<Studio> safe(this);
        chooser->launchAsync(flags|juce::FileBrowserComponent::canSelectFiles,[safe,writing,midi](const juce::FileChooser& c) {
            if(!safe || c.getResult()==juce::File()) return;
            safe->run([&] {
                const auto file=c.getResult();
                if(!writing && midi && file.getFileExtension().toLowerCase()!=".mid" && file.getFileExtension().toLowerCase()!=".midi") {
                    safe->showAudioOptions(file); return;
                }
                if(writing) { if(midi) studio::writeMidi(file,safe->history.score()); else studio::writeProject(file,safe->history.score()); }
                else { auto score=midi ? studio::readMidi(file) : studio::readProject(file); safe->stopPlayback(); safe->clearAI(); safe->history.commit(score); safe->selected=0; safe->restoreHarmony(); safe->harmonyReport.setText(uiText("工程已打开；点击分析和声可重新查看依据。"),false); safe->refresh(); }
                safe->status.setText((writing ? uiText("已保存：") : uiText("已打开："))+file.getFileName(),juce::dontSendNotification);
            });
        });
    }
    studio::History history;
    studio::AIClient ai, noteClient;
    juce::ToggleButton policyEnabled {uiText("使用旋律条件")},policyHorizontal {uiText("横向发展偏好")},policyClosing {uiText("乐句收束偏好")};
    juce::ComboBox policyKey,policyLow,policyHigh;
    juce::ToggleButton loopGuard {uiText("同音保护（最多4次）")};
    juce::ToggleButton noteCompletion {uiText("自动补全 · Tab接受 / Esc取消（实验版）")};
    studio::Note ghost;
    bool ghostResearch=false, ghostValid=false, noteBusy=false;
    int noteSerial=0, noteRequestSerial=-1;
    double noteDue=0, noteEditStarted=0;
    std::string ghostTrack;
    studio::Score suggestion;
    bool hasSuggestion=false, aiBusy=false, audioDraft=false, phraseContinuation=false;
    std::unique_ptr<juce::AlertWindow> audioOptions;
    int jobSerial=0, variation=0, arrangeVariation=0;
    std::string autoMelodyId;
    studio::Score dragScore;
    int selected=0, dragIndex=-1;
    int rollLowPitch=36,rollHighPitch=84;
    const std::vector<std::string> ids {"piano","epiano","strings","bass","guitar","flute","synth","pad","drums"};
    studio::StudioEngine engine;
    juce::AudioDeviceManager device;
    juce::AudioSourcePlayer player;
    juce::TextButton play {uiText("播放")}, stop {uiText("停止")}, add {uiText("添加声部")}, open {uiText("打开工程")}, save {uiText("保存工程")}, importAudio {uiText("音频转旋律")}, importMidi {uiText("导入文件")}, exportMidi {uiText("导出 MIDI")}, undo {uiText("撤销")}, redo {uiText("重做")}, mute {uiText("静音")}, solo {uiText("独奏")};
    juce::TextButton checkAI {uiText("检查音乐模型")}, continueAI {uiText("AI续写1小节")}, arrangeAI {uiText("多乐器编配")}, previewAI {uiText("试听建议")}, acceptAI {uiText("接受建议")}, cancelAI {uiText("取消AI建议")};
    juce::ToggleButton useGuitar {uiText("吉他")}, useBass {uiText("低音")}, useStrings {uiText("弦乐")}, useDrums {uiText("鼓")};
    juce::ComboBox instrument, trackChoice, arrangeLength, noteModel;
    juce::Slider tempo, volume, pan, arrangeStart;
    juce::TextButton autoArrange {uiText("按这条旋律自动配器")};
    juce::Label autoHint;
    juce::ToggleButton showAdvanced {uiText("自选编配 / 和弦（高级）")};
    bool fontEnabled=true;
    juce::TextButton analyzeHarmony {uiText("分析和声")}, loadFont {uiText("加载SF2音源")}, compareFont {uiText("切换新/旧音源")};
    juce::ToggleButton guideHarmony {uiText("和声引导")}, roomSound {uiText("少量混响")};
    juce::TextEditor chordEditor, harmonyReport, predictionEvidence;
    juce::Label soundLabel;
    juce::Label arrangeLabel;
    juce::Label status, title, clock, model, timelineTitle, rollTitle, tempoTitle, volumeTitle, panTitle;
    juce::Rectangle<int> timeline, roll, pianoKeys;
    std::unique_ptr<juce::FileChooser> chooser;
};
class Window final : public juce::DocumentWindow {
public:
    Window() : DocumentWindow("Midi Studio",juce::Colour(0xff101824),allButtons) {
        setUsingNativeTitleBar(true); setContentOwned(new Studio(),true); setResizable(true,false);
        setResizeLimits(1000,700,2400,1600); centreWithSize(getWidth(),getHeight()); setVisible(true);
    }
    void closeButtonPressed() override { juce::JUCEApplication::getInstance()->systemRequestedQuit(); }
};
class Application final : public juce::JUCEApplication {
public:
    const juce::String getApplicationName() override { return "Midi Studio"; }
    const juce::String getApplicationVersion() override { return "0.9.2"; }
    void initialise(const juce::String&) override { window=std::make_unique<Window>(); }
    void shutdown() override { window.reset(); }
private: std::unique_ptr<Window> window;
};
}
START_JUCE_APPLICATION(Application)
