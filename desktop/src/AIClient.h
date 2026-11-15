#pragma once
#include <juce_events/juce_events.h>
#include <functional>

namespace studio {
// Bounded loopback HTTP on a worker; never called from the audio thread.
class AIClient final : private juce::Thread {
public:
    using Completion = std::function<void(juce::var, juce::String)>;
    AIClient() : juce::Thread("Music model client") {}
    ~AIClient() override { stopThread(5000); }
    bool request(juce::var payload, bool health, Completion completion) {
        if (isThreadRunning()) return false;
        body = std::move(payload); checkHealth = health; callback = std::move(completion);
        startThread(); return true;
    }
    void cancel() { signalThreadShouldExit(); }
private:
    void run() override {
        juce::var result; juce::String error;
        try {
            juce::StreamingSocket socket;
            if (!socket.connect("127.0.0.1", 54329, 2500))
                throw std::runtime_error("尚未连接音乐模型。请双击更新包中的“启动研究检查AI.command”启动本地服务。");
            const auto payload = checkHealth ? juce::String() : juce::JSON::toString(body, true);
            const auto header = (checkHealth ? juce::String("GET /health") : juce::String("POST /continue")) +
                " HTTP/1.0\r\nHost: 127.0.0.1:54329\r\nX-Studio-Client: native-v1\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                juce::String(static_cast<int>(payload.getNumBytesAsUTF8())) + "\r\n\r\n" + payload;
            const char* data = header.toRawUTF8();
            int left = static_cast<int>(header.getNumBytesAsUTF8());
            while (left > 0 && !threadShouldExit()) {
                const int sent = socket.write(data, left);
                if (sent <= 0) throw std::runtime_error("音乐模型请求发送失败");
                data += sent; left -= sent;
            }
            juce::MemoryBlock response;
            const auto deadline = juce::Time::getMillisecondCounterHiRes() + (checkHealth ? 5000 : body["task"].toString()=="next_note" ? (body["note_model"].toString()=="legacy" ? 30000 : 5000) : (body["task"].toString()=="accompany" || body["task"].toString()=="arrange_melody") ? 1200000 : 300000);
            char chunk[8192];
            while (!threadShouldExit()) {
                if (juce::Time::getMillisecondCounterHiRes() > deadline) throw std::runtime_error("音乐模型响应超时；原工程已保留");
                const int ready = socket.waitUntilReady(true, 100);
                if (ready < 0) break;
                if (ready == 0) continue;
                const int count = socket.read(chunk, sizeof(chunk), false);
                if (count <= 0) break;
                response.append(chunk, static_cast<size_t>(count));
                if (response.getSize() > 2000000) throw std::runtime_error("模型响应超过2MB");
            }
            if (threadShouldExit()) return;
            const auto raw = juce::String::fromUTF8(static_cast<const char*>(response.getData()), static_cast<int>(response.getSize()));
            const auto split = raw.indexOf("\r\n\r\n");
            if (split < 0 || juce::JSON::parse(raw.substring(split + 4), result).failed() || !result.isObject())
                throw std::runtime_error("音乐模型返回了无效响应");
            if (!raw.upToFirstOccurrenceOf("\r\n", false, false).contains(" 200 ")) {
                error = result["error"].toString();
                if (error.isEmpty()) error = juce::String::fromUTF8("音乐模型请求失败");
            }
        } catch (const std::exception& e) { error = juce::String::fromUTF8(e.what()); }
        if (threadShouldExit()) return;
        auto complete = callback;
        juce::MessageManager::callAsync([complete, result, error] { complete(result, error); });
    }
    juce::var body;
    bool checkHealth = false;
    Completion callback;
};
}
