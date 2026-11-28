#include "cudamath/repl.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <wincodec.h>

#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Data.Pdf.h>
#include <winrt/Windows.Storage.h>

#include <iostream>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#pragma comment(lib, "windowsapp.lib")
#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "ole32.lib")

namespace {

int gPasses = 0;
int gFailures = 0;

void check(bool ok, const std::string& name, const std::string& detail) {
    if (ok) {
        ++gPasses;
        std::cout << "PASS  " << name << '\n';
        return;
    }
    ++gFailures;
    std::cout << "FAIL  " << name;
    if (!detail.empty()) std::cout << ": " << detail;
    std::cout << '\n';
}

std::string run(cudamath::Engine& engine, cudamath::Session& session, const std::string& input) {
    return cudamath::execute(engine, session, input).output;
}

void expectError(cudamath::Engine& engine, const char* name, const char* command) {
    auto& session = engine.createSession();
    const auto output = run(engine, session, command);
    const bool rejected = output.rfind("Error:", 0) == 0 && output.find("unknown function") == std::string::npos &&
                          output.find("undefined variable") == std::string::npos;
    check(rejected, name, output);
    engine.destroySession(session);
}

bool openClipboard() {
    for (int attempt = 0; attempt < 50; ++attempt) {
        if (OpenClipboard(nullptr)) return true;
        Sleep(50);
    }
    return false;
}

struct ImageSize {
    unsigned width{0};
    unsigned height{0};
    bool ok{false};
};

ImageSize decodePng(const std::vector<unsigned char>& bytes) {
    ImageSize size;
    IWICImagingFactory* factory = nullptr;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory)))) {
        return size;
    }
    IWICStream* stream = nullptr;
    factory->CreateStream(&stream);
    if (stream != nullptr &&
        SUCCEEDED(stream->InitializeFromMemory(const_cast<unsigned char*>(bytes.data()), static_cast<DWORD>(bytes.size())))) {
        IWICBitmapDecoder* decoder = nullptr;
        if (SUCCEEDED(factory->CreateDecoderFromStream(stream, nullptr, WICDecodeMetadataCacheOnLoad, &decoder)) &&
            decoder != nullptr) {
            IWICBitmapFrameDecode* frame = nullptr;
            if (SUCCEEDED(decoder->GetFrame(0, &frame)) && frame != nullptr) {
                UINT width = 0;
                UINT height = 0;
                if (SUCCEEDED(frame->GetSize(&width, &height)) && width > 0 && height > 0) {
                    size.width = width;
                    size.height = height;
                    size.ok = true;
                }
                frame->Release();
            }
            decoder->Release();
        }
    }
    if (stream != nullptr) stream->Release();
    factory->Release();
    return size;
}

ImageSize pastedPng() {
    ImageSize size;
    const UINT format = RegisterClipboardFormatW(L"PNG");
    if (format == 0 || !openClipboard()) return size;
    HANDLE data = GetClipboardData(format);
    if (data != nullptr) {
        const auto bytes = static_cast<std::size_t>(GlobalSize(data));
        void* locked = GlobalLock(data);
        if (locked != nullptr && bytes > 8) {
            const auto* begin = static_cast<const unsigned char*>(locked);
            size = decodePng(std::vector<unsigned char>(begin, begin + bytes));
        }
        if (locked != nullptr) GlobalUnlock(data);
    }
    CloseClipboard();
    return size;
}

ImageSize pastedDib() {
    ImageSize size;
    if (!openClipboard()) return size;
    HANDLE data = GetClipboardData(CF_DIB);
    if (data != nullptr) {
        void* locked = GlobalLock(data);
        if (locked != nullptr) {
            const auto* header = static_cast<const BITMAPINFOHEADER*>(locked);
            if (header->biSize >= sizeof(BITMAPINFOHEADER) && header->biBitCount == 24 && header->biWidth > 0 &&
                header->biHeight != 0) {
                size.width = static_cast<unsigned>(header->biWidth);
                size.height = static_cast<unsigned>(header->biHeight < 0 ? -header->biHeight : header->biHeight);
                size.ok = true;
            }
        }
        if (locked != nullptr) GlobalUnlock(data);
    }
    CloseClipboard();
    return size;
}

bool reopenPdf(const std::filesystem::path& path, std::string& detail) {
    try {
        const auto absolute = std::filesystem::absolute(path).wstring();
        auto file = winrt::Windows::Storage::StorageFile::GetFileFromPathAsync(absolute).get();
        auto document = winrt::Windows::Data::Pdf::PdfDocument::LoadFromFileAsync(file).get();
        if (document.PageCount() != 1) {
            detail = "page count " + std::to_string(document.PageCount());
            return false;
        }
        const auto page = document.GetPage(0);
        const auto box = page.Size();
        if (box.Width <= 0 || box.Height <= 0) {
            detail = "empty page";
            return false;
        }
        return true;
    } catch (const winrt::hresult_error& error) {
        detail = winrt::to_string(error.message());
        return false;
    }
}

void expectRoundtrip(cudamath::Engine& engine, const char* name, const char* command, const char* pdf) {
    auto& session = engine.createSession();
    const std::string script = std::string(command) + "\ncopyplot(id)\nsaveplot(id, '" + pdf + "')\n";
    const auto output = run(engine, session, script);
    const bool created = output.rfind("Error:", 0) != 0 && std::filesystem::exists(pdf);
    check(created, std::string(name) + " saveplot writes a pdf", output);
    std::string detail;
    check(created && reopenPdf(pdf, detail), std::string(name) + " pdf reopens", detail.empty() ? output : detail);
    const ImageSize png = created ? pastedPng() : ImageSize{};
    const ImageSize dib = created ? pastedDib() : ImageSize{};
    check(png.ok, std::string(name) + " clipboard PNG pastes", output);
    check(dib.ok && png.ok && png.width == dib.width && png.height == dib.height,
          std::string(name) + " clipboard DIB pastes", output);
    engine.destroySession(session);
}

bool runCli(const std::filesystem::path& exe, const std::string& script, std::string& detail) {
    const auto log = std::filesystem::path("tests/_out/cli-figure.txt");
    const std::string command = "cmd /c \"\"" + exe.string() + "\" > \"" + log.string() + "\" 2>&1\"";
    FILE* pipe = _popen(command.c_str(), "w");
    if (pipe == nullptr) {
        detail = "could not start the console";
        return false;
    }
    const auto wrote = std::fwrite(script.data(), 1, script.size(), pipe);
    const int code = _pclose(pipe);
    if (wrote != script.size() || code != 0) {
        detail = "console exit " + std::to_string(code);
        return false;
    }
    return true;
}

}  // namespace

std::pair<int, int> checkFigures(cudamath::Engine& engine) {
    gPasses = 0;
    gFailures = 0;
    winrt::init_apartment(winrt::apartment_type::multi_threaded);

    const char* errors[][2] = {
        {"plot rejects no arguments", "plot()"},
        {"plot rejects an empty vector", "plot(zeros(0, 1))"},
        {"plot rejects a matrix that is not n-by-2", "plot(zeros(4, 3))"},
        {"scatter rejects no arguments", "scatter()"},
        {"scatter rejects a matrix that is not n-by-2", "scatter(zeros(4, 3))"},
        {"scatter rejects different lengths", "scatter([1; 2], [1; 2; 3])"},
        {"scatter3 rejects no arguments", "scatter3()"},
        {"scatter3 rejects an n-by-2 matrix", "scatter3(zeros(4, 2))"},
        {"plot3 rejects no arguments", "plot3()"},
        {"plot3 rejects two vectors", "plot3([1; 2], [1; 2])"},
        {"bar rejects no arguments", "bar()"},
        {"bar rejects an empty vector", "bar(zeros(0, 1))"},
        {"barh rejects no arguments", "barh()"},
        {"bar3 rejects no arguments", "bar3()"},
        {"bar3 rejects a vector", "bar3([1 2 3])"},
        {"histogram rejects no arguments", "histogram()"},
        {"histogram rejects a matrix", "histogram(zeros(2, 3))"},
        {"surf rejects no arguments", "surf()"},
        {"surf rejects a vector", "surf([1 2 3])"},
        {"mesh rejects no arguments", "mesh()"},
        {"mesh rejects a vector", "mesh(zeros(8, 1))"},
        {"copyplot rejects a session with no figure", "copyplot()"},
        {"copyplot rejects a missing figure", "copyplot(1)"},
        {"saveplot rejects a session with no figure", "saveplot('tests/_out/none.pdf')"},
        {"saveplot rejects a missing figure", "saveplot(1, 'tests/_out/none.pdf')"},
    };
    for (const auto& entry : errors) expectError(engine, entry[0], entry[1]);
    {
        auto& session = engine.createSession();
        const auto plotted = run(engine, session, "plot([1 2 3])");
        if (plotted.rfind("Error:", 0) == 0) {
            check(false, "saveplot rejects a non-pdf path", plotted);
        } else {
            const auto output = run(engine, session, "saveplot('tests/_out/chart.png')");
            check(output.rfind("Error:", 0) == 0, "saveplot rejects a non-pdf path", output);
        }
        engine.destroySession(session);
    }

    expectRoundtrip(engine, "plot", "id = plot([1 2 3 4]);", "tests/_out/host-plot.pdf");
    expectRoundtrip(engine, "scatter", "id = scatter([1 2; 3 4; 5 6]);", "tests/_out/host-scatter.pdf");
    expectRoundtrip(engine, "scatter3", "id = scatter3([1 2 3; 4 5 6; 7 8 9]);", "tests/_out/host-scatter3.pdf");
    expectRoundtrip(engine, "plot3", "id = plot3([1 2 3; 4 5 6; 7 8 9]);", "tests/_out/host-plot3.pdf");
    expectRoundtrip(engine, "bar", "id = bar([1 2 3 4]);", "tests/_out/host-bar.pdf");
    expectRoundtrip(engine, "barh", "id = barh([1; 2; 3; 4]);", "tests/_out/host-barh.pdf");
    expectRoundtrip(engine, "bar3", "id = bar3([1 2; 3 4]);", "tests/_out/host-bar3.pdf");
    expectRoundtrip(engine, "histogram", "id = histogram([1 1 2 3 3 3]);", "tests/_out/host-histogram.pdf");
    expectRoundtrip(engine, "surf", "id = surf([1 2 3; 4 5 6; 7 8 9]);", "tests/_out/host-surf.pdf");
    expectRoundtrip(engine, "mesh", "id = mesh([1 2 3; 4 5 6; 7 8 9]);", "tests/_out/host-mesh.pdf");

    wchar_t buffer[MAX_PATH]{};
    GetModuleFileNameW(nullptr, buffer, MAX_PATH);
    const auto cli = std::filesystem::path(buffer).parent_path() / "CudaMathCli.exe";
    std::string detail;
    const bool saved = runCli(cli, "plot([1 2 3 4])\nsaveplot('tests/_out/cli-plot.pdf')\nexit\n", detail);
    check(saved && std::filesystem::exists("tests/_out/cli-plot.pdf"), "console saveplot writes a pdf", detail);
    std::string pdfDetail;
    check(saved && reopenPdf("tests/_out/cli-plot.pdf", pdfDetail), "console saveplot pdf reopens", pdfDetail);
    const bool copied = runCli(cli, "plot([1 2 3 4])\ncopyplot()\nexit\n", detail);
    const ImageSize png = copied ? pastedPng() : ImageSize{};
    const ImageSize dib = copied ? pastedDib() : ImageSize{};
    check(copied && png.ok, "console copyplot PNG pastes", detail);
    check(copied && dib.ok && png.ok && png.width == dib.width && png.height == dib.height,
          "console copyplot DIB pastes", detail);

    return {gPasses, gFailures};
}
