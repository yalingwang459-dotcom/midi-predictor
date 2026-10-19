#include <JuceHeader.h>
#include "Score.h"
#include "ProjectIO.h"
#include "StudioEngine.h"
#include "Text.h"
#include "AIClient.h"
#include "AISuggestion.h"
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
        for (auto* button : {&play, &stop, &add, &open, &save, &importMidi, &exportMidi, &undo, &redo, &mute, &solo, &checkAI, &continueAI, &previewAI, &acceptAI, &cancelAI}) addAndMakeVisible(button);
        for (auto* label : {&status, &title, &clock, &model, &timelineTitle, &rollTitle, &tempoTitle, &volumeTitle, &panTitle}) addAndMakeVisible(label);
        for (auto* control : std::initializer_list<juce::Component*>{&instrument, &trackChoice, &tempo, &volume, &pan}) addAndMakeVisible(control);
        title.setText(uiText("Midi Studio · 原生桌面开发版 0.2 · AI续写"), juce::dontSendNotification);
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
        previewAI.onClick = [this] { run([this] {
            if (!hasSuggestion) throw std::runtime_error("还没有续写建议，请先点击AI续写");
            player.setSource(nullptr); engine.load(suggestion); player.setSource(&engine);
            status.setText(uiText("试听原曲与金色续写建议；尚未写入工程。"),juce::dontSendNotification);
        }); };
        acceptAI.onClick = [this] { run([this] {
            if (!hasSuggestion) return;
            stopPlayback(); history.commit(suggestion); clearAI(); refresh();
            status.setText(uiText("续写已接受，可撤销；保存工程后会保留这些音符。"),juce::dontSendNotification);
        }); };
        cancelAI.onClick = [this] { stopPlayback(); clearAI(); refresh(); status.setText(uiText("已取消建议或等待；原曲保留。"),juce::dontSendNotification); };
        undo.onClick = [this] { stopPlayback(); clearAI(); history.undo(); refresh(); };
        redo.onClick = [this] { stopPlayback(); clearAI(); history.redo(); refresh(); };
        add.onClick = [this] { run([this] {
            if (hasSuggestion || aiBusy) throw std::runtime_error("请先接受或取消AI建议");
            auto score = history.score(); studio::Track track;
            track.id = juce::Uuid().toString().toStdString(); track.name = uiText("声部 ").toStdString() + std::to_string(score.tracks.size()+1);
            score.tracks.push_back(track); history.commit(score); selected = static_cast<int>(score.tracks.size())-1; stopPlayback(); refresh();
        }); };
        trackChoice.onChange = [this] { selected = trackChoice.getSelectedId()-1; refresh(); };
        instrument.onChange = [this] { edit([this](studio::Score& s) {
            s.tracks[static_cast<size_t>(selected)].instrument = ids[static_cast<size_t>(instrument.getSelectedId()-1)];
        }); };
        mute.onClick = [this] { edit([this](studio::Score& s) { auto& t=s.tracks[static_cast<size_t>(selected)]; t.mute=!t.mute; }); };
        solo.onClick = [this] { edit([this](studio::Score& s) { auto& t=s.tracks[static_cast<size_t>(selected)]; t.solo=!t.solo; }); };
        tempo.onDragStart = volume.onDragStart = pan.onDragStart = [this] { stopPlayback(); };
        tempo.onDragEnd = [this] { edit([this](studio::Score& s) { s.tempo=tempo.getValue(); }); };
        volume.onDragEnd = [this] { edit([this](studio::Score& s) { s.tracks[static_cast<size_t>(selected)].volume=volume.getValue(); }); };
        pan.onDragEnd = [this] { edit([this](studio::Score& s) { s.tracks[static_cast<size_t>(selected)].pan=pan.getValue(); }); };
        open.onClick = [this] { choose(false, false); }; save.onClick = [this] { choose(true, false); };
        importMidi.onClick = [this] { choose(false, true); }; exportMidi.onClick = [this] { choose(true, true); };
        const auto error = device.initialiseWithDefaultDevices(0,2);
        if (error.isNotEmpty()) status.setText(uiText("音频设备未打开：") + error, juce::dontSendNotification);
        device.addAudioCallback(&player);
        refresh(); startTimerHz(30);
    }
    ~Studio() override { stopTimer(); player.setSource(nullptr); device.removeAudioCallback(&player); }
    void resized() override {
        auto bounds = getLocalBounds().reduced(18); title.setBounds(bounds.removeFromTop(30));
        auto row = bounds.removeFromTop(36);
        for (auto* b : {&open, &save, &importMidi, &exportMidi, &undo, &redo, &add}) b->setBounds(row.removeFromLeft(110).reduced(2));
        row = bounds.removeFromTop(36);
        play.setBounds(row.removeFromLeft(90)); stop.setBounds(row.removeFromLeft(90)); clock.setBounds(row.removeFromLeft(150));
        tempoTitle.setBounds(row.removeFromLeft(78)); tempo.setBounds(row.removeFromLeft(155)); model.setBounds(row);
        row = bounds.removeFromTop(36);
        trackChoice.setBounds(row.removeFromLeft(180).reduced(2)); instrument.setBounds(row.removeFromLeft(135).reduced(2));
        mute.setBounds(row.removeFromLeft(70).reduced(2)); solo.setBounds(row.removeFromLeft(70).reduced(2));
        volumeTitle.setBounds(row.removeFromLeft(42)); volume.setBounds(row.removeFromLeft(155)); panTitle.setBounds(row.removeFromLeft(42)); pan.setBounds(row.removeFromLeft(155));
        row = bounds.removeFromTop(40);
        for (auto* b : {&checkAI, &continueAI, &previewAI, &acceptAI, &cancelAI}) b->setBounds(row.removeFromLeft(155).reduced(2));
        status.setBounds(bounds.removeFromBottom(45));
        timelineTitle.setBounds(bounds.removeFromTop(26));
        timeline = bounds.removeFromTop(juce::jmin(220,bounds.getHeight()/3)).reduced(0,8);
        rollTitle.setBounds(bounds.removeFromTop(26));
        roll = bounds.reduced(0,8); repaint();
    }
    void paint(juce::Graphics& g) override {
        g.fillAll(juce::Colour(0xff101824));
        const auto& score = displayed();
        const double length = score.endBeat();
        g.setColour(juce::Colour(0xff1a2a40)); g.fillRect(timeline); g.fillRect(roll);
        const int trackHeight = juce::jmax(12, timeline.getHeight()/static_cast<int>(score.tracks.size()));
        for (size_t i = 0; i < score.tracks.size(); ++i) {
            const auto& t = score.tracks[i];
            g.setColour(static_cast<int>(i)==selected ? juce::Colour(0xff93c2ff) : juce::Colours::grey);
            g.drawText(juce::String(t.name), timeline.getX()+3, timeline.getY()+static_cast<int>(i)*trackHeight, 120, trackHeight, juce::Justification::centredLeft);
            for (const auto& n : t.notes) {
                const auto x = timeline.getX()+130+static_cast<int>((timeline.getWidth()-135)*n.start/length);
                const auto w = juce::jmax(2,static_cast<int>((timeline.getWidth()-135)*n.duration/length));
                g.fillRect(x,timeline.getY()+static_cast<int>(i)*trackHeight+trackHeight/2,w,3);
            }
        }
        for (int i=0; i<=48; ++i) {
            const int y = roll.getY()+i*roll.getHeight()/48;
            g.setColour(i%12==0 ? juce::Colour(0xff54708b) : juce::Colour(0xff26374b));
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
            g.setColour(hasSuggestion && i>=history.score().tracks[static_cast<size_t>(selected)].notes.size() ? juce::Colour(0xffffc366) : juce::Colour(0xff65a6ff));
            g.fillRect(noteRect(visibleNotes[i]));
        }
        if (engine.isPlaying()) {
            g.setColour(juce::Colours::coral);
            g.drawVerticalLine(roll.getX()+static_cast<int>(engine.beat()*roll.getWidth()/length), static_cast<float>(roll.getY()), static_cast<float>(roll.getBottom()));
        }
    }
    void mouseDoubleClick(const juce::MouseEvent& e) override {
        if (!roll.contains(e.getPosition())) return;
        edit([&](studio::Score& s) { auto n = pointNote(e.getPosition()); s.tracks[static_cast<size_t>(selected)].notes.push_back(n); });
    }
    void mouseDown(const juce::MouseEvent& e) override {
        dragIndex = -1;
        if (timeline.contains(e.getPosition())) {
            const int height = juce::jmax(12,timeline.getHeight()/static_cast<int>(history.score().tracks.size()));
            selected = juce::jlimit(0,static_cast<int>(history.score().tracks.size())-1,(e.y-timeline.getY())/height); refresh(); return;
        }
        if (hasSuggestion || aiBusy) { status.setText(uiText("请先接受或取消AI建议再编辑音符。"),juce::dontSendNotification); return; }
        const auto& notes = history.score().tracks[static_cast<size_t>(selected)].notes;
        for (size_t i=0; i<notes.size(); ++i) if (noteRect(notes[i]).contains(e.getPosition())) {
            if (e.mods.isPopupMenu()) { edit([&](studio::Score& s) { auto& v=s.tracks[static_cast<size_t>(selected)].notes; v.erase(v.begin()+static_cast<int>(i)); }); return; }
            dragIndex = static_cast<int>(i); dragScore = history.score(); stopPlayback(); break;
        }
    }
    void mouseUp(const juce::MouseEvent& e) override {
        if (dragIndex<0 || e.getDistanceFromDragStart()<4) return;
        run([&] { auto n = pointNote(e.getPosition()); auto& target=dragScore.tracks[static_cast<size_t>(selected)].notes[static_cast<size_t>(dragIndex)];
            target.start=n.start; target.pitch=n.pitch; history.commit(dragScore); refresh(); }); dragIndex=-1;
    }
private:
    const studio::Score& displayed() const { return hasSuggestion ? suggestion : history.score(); }
    void clearAI() { ++jobSerial; ai.cancel(); aiBusy=false; hasSuggestion=false; }
    void startAI(bool health) { run([&] {
        if (hasSuggestion || aiBusy) throw std::runtime_error("请先接受或取消当前AI建议");
        const auto source=history.score();
        const auto id=source.tracks[static_cast<size_t>(selected)].id;
        if (!health && source.tracks[static_cast<size_t>(selected)].notes.empty()) throw std::runtime_error("先双击网格写入音符或导入MIDI，再点击AI续写");
        juce::var payload(new juce::DynamicObject());
        payload.getDynamicObject()->setProperty("project",studio::projectJson(source));
        payload.getDynamicObject()->setProperty("selected_track_id",juce::String(id));
        payload.getDynamicObject()->setProperty("bars",1);
        payload.getDynamicObject()->setProperty("seed",42+variation++);
        const auto serial=++jobSerial;
        juce::Component::SafePointer<Studio> safe(this);
        const bool started=ai.request(payload,health,[safe,source,id,serial,health](juce::var response,juce::String error) {
            if (!safe || safe->jobSerial!=serial) return;
            safe->aiBusy=false;
            safe->run([&] {
                if(error.isNotEmpty()) { safe->status.setText(error,juce::dontSendNotification); safe->refresh(); return; }
                const auto info=health ? response : response["model"];
                if(!info.isObject() || !static_cast<bool>(info["ready"]) || info["sha256"].toString().length()!=64 ||
                   (info["model"].toString()!="aria-medium-gen" && (info["model"].toString()!="music-event-transformer" || static_cast<int>(info["trained_steps"])<=0)))
                    throw std::runtime_error("服务没有提供有效音乐权重标识，未接受生成结果");
                safe->model.setText(info["model"].toString()+uiText(" · 权重 ")+info["sha256"].toString().substring(0,8),juce::dontSendNotification);
                if(health) safe->status.setText(uiText("真实权重已连接；Aria仅续写钢琴，不生成多乐器编曲。选中有音符声部后点击续写。"),juce::dontSendNotification);
                else {
                    safe->suggestion=studio::applySuggestion(source,id,response);
                    safe->hasSuggestion=true;
                    safe->status.setText(uiText("续写建议已生成，金色音符尚未接受。服务耗时 ")+response["request_ms"].toString()+uiText(" ms；请试听后接受或取消。"),juce::dontSendNotification);
                }
                safe->refresh();
            });
            safe->refresh();
        });
        if (!started) throw std::runtime_error("上一次本地请求正在结束，请稍等后再试");
        aiBusy=true; refresh();
        status.setText(health ? uiText("正在连接音乐模型…") : uiText("音乐模型正在续写，原曲保留；此功能是短句生成，不是实时下一音符预测。"),juce::dontSendNotification);
    }); }
    template<class F> void run(F action) { try { action(); } catch(const std::exception& error) { status.setText(juce::String::fromUTF8(error.what()),juce::dontSendNotification); } }
    template<class F> void edit(F action) { run([&] {
        if(hasSuggestion || aiBusy) throw std::runtime_error("请先接受或取消AI建议");
        stopPlayback(); auto score=history.score(); action(score); history.commit(score); refresh();
    }); }
    void stopPlayback() { player.setSource(nullptr); repaint(); }
    void timerCallback() override { clock.setText(juce::String(engine.beat(),2)+uiText(" 拍"),juce::dontSendNotification); repaint(); }
    void refresh() {
        previewAI.setEnabled(hasSuggestion); acceptAI.setEnabled(hasSuggestion); cancelAI.setEnabled(hasSuggestion || aiBusy);
        continueAI.setEnabled(!hasSuggestion && !aiBusy); checkAI.setEnabled(!hasSuggestion && !aiBusy);
        selected=juce::jlimit(0,static_cast<int>(history.score().tracks.size())-1,selected);
        trackChoice.clear(juce::dontSendNotification);
        for(size_t i=0;i<history.score().tracks.size();++i) trackChoice.addItem(juce::String(history.score().tracks[i].name),static_cast<int>(i)+1);
        trackChoice.setSelectedId(selected+1,juce::dontSendNotification);
        const auto& t=history.score().tracks[static_cast<size_t>(selected)];
        const auto found=std::find(ids.begin(),ids.end(),t.instrument);
        instrument.setSelectedId(static_cast<int>(std::distance(ids.begin(),found))+1,juce::dontSendNotification);
        tempo.setValue(history.score().tempo,juce::dontSendNotification); volume.setValue(t.volume,juce::dontSendNotification); pan.setValue(t.pan,juce::dontSendNotification);
        mute.setToggleState(t.mute,juce::dontSendNotification); solo.setToggleState(t.solo,juce::dontSendNotification); repaint();
    }
    juce::Rectangle<int> noteRect(const studio::Note& n) const {
        const double length=displayed().endBeat();
        return {roll.getX()+static_cast<int>(n.start/length*roll.getWidth()), roll.getY()+static_cast<int>((84-n.pitch)*roll.getHeight()/48.0),
            juce::jmax(3,static_cast<int>(n.duration/length*roll.getWidth())),juce::jmax(3,roll.getHeight()/48)};
    }
    studio::Note pointNote(juce::Point<int> p) const {
        const auto& s=history.score();
        const double start=std::floor(juce::jlimit(0.0,0.999,(p.x-roll.getX())/static_cast<double>(roll.getWidth()))*s.endBeat()*2)/2;
        return {juce::jlimit(36,84,84-static_cast<int>((p.y-roll.getY())*48.0/roll.getHeight())),start,0.5,80};
    }
    void choose(bool writing, bool midi) {
        chooser=std::make_unique<juce::FileChooser>(writing ? uiText("保存") : uiText("打开"),juce::File(),midi ? "*.mid" : "*.json");
        auto flags=writing ? juce::FileBrowserComponent::saveMode|juce::FileBrowserComponent::warnAboutOverwriting : juce::FileBrowserComponent::openMode;
        juce::Component::SafePointer<Studio> safe(this);
        chooser->launchAsync(flags|juce::FileBrowserComponent::canSelectFiles,[safe,writing,midi](const juce::FileChooser& c) {
            if(!safe || c.getResult()==juce::File()) return;
            safe->run([&] {
                const auto file=c.getResult();
                if(writing) { if(midi) studio::writeMidi(file,safe->history.score()); else studio::writeProject(file,safe->history.score()); }
                else { auto score=midi ? studio::readMidi(file) : studio::readProject(file); safe->stopPlayback(); safe->clearAI(); safe->history.commit(score); safe->selected=0; safe->refresh(); }
                safe->status.setText((writing ? uiText("已保存：") : uiText("已打开："))+file.getFileName(),juce::dontSendNotification);
            });
        });
    }
    studio::History history;
    studio::AIClient ai;
    studio::Score suggestion;
    bool hasSuggestion=false, aiBusy=false;
    int jobSerial=0, variation=0;
    studio::Score dragScore;
    int selected=0, dragIndex=-1;
    const std::vector<std::string> ids {"piano","epiano","strings","bass","guitar","flute","synth","pad","drums"};
    studio::StudioEngine engine;
    juce::AudioDeviceManager device;
    juce::AudioSourcePlayer player;
    juce::TextButton play {uiText("播放")}, stop {uiText("停止")}, add {uiText("添加声部")}, open {uiText("打开工程")}, save {uiText("保存工程")}, importMidi {uiText("导入 MIDI")}, exportMidi {uiText("导出 MIDI")}, undo {uiText("撤销")}, redo {uiText("重做")}, mute {uiText("静音")}, solo {uiText("独奏")};
    juce::TextButton checkAI {uiText("检查音乐模型")}, continueAI {uiText("AI续写1小节")}, previewAI {uiText("试听建议")}, acceptAI {uiText("接受建议")}, cancelAI {uiText("取消AI建议")};
    juce::ComboBox instrument, trackChoice;
    juce::Slider tempo, volume, pan;
    juce::Label status, title, clock, model, timelineTitle, rollTitle, tempoTitle, volumeTitle, panTitle;
    juce::Rectangle<int> timeline, roll;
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
    const juce::String getApplicationVersion() override { return "0.2.0"; }
    void initialise(const juce::String&) override { window=std::make_unique<Window>(); }
    void shutdown() override { window.reset(); }
private: std::unique_ptr<Window> window;
};
}
START_JUCE_APPLICATION(Application)
