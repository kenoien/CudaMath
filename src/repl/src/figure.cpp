#include "cudamath/session.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cudamath {
namespace {

constexpr int kWidth = 480;
constexpr int kHeight = 320;
constexpr int kMargin = 36;

struct Series {
    std::vector<double> x;
    std::vector<double> y;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

bool isVector(const Value& value) {
    return !value.isString && value.numel() > 0 && (value.rows == 1 || value.cols == 1);
}

std::vector<double> elements(const Value& value) {
    std::vector<double> out(static_cast<std::size_t>(value.numel()));
    for (std::int64_t i = 0; i < value.numel(); ++i) out[static_cast<std::size_t>(i)] = value.get(i);
    return out;
}

std::vector<double> column(const Value& value, std::int64_t col) {
    std::vector<double> out(static_cast<std::size_t>(value.rows));
    for (std::int64_t row = 0; row < value.rows; ++row) {
        out[static_cast<std::size_t>(row)] = value.get(row + col * value.rows);
    }
    return out;
}

void requireNumeric(const Value& value, const std::string& kind) {
    if (value.isString) fail(kind + " needs a numeric array");
}

struct Canvas {
    int width{kWidth};
    int height{kHeight};
    std::vector<unsigned char> rgb;

    Canvas() : rgb(static_cast<std::size_t>(width * height * 3), 255) {}

    void pixel(int x, int y, unsigned char r, unsigned char g, unsigned char b) {
        if (x < 0 || y < 0 || x >= width || y >= height) return;
        const std::size_t at = (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)) * 3;
        rgb[at] = r;
        rgb[at + 1] = g;
        rgb[at + 2] = b;
    }

    void line(int x0, int y0, int x1, int y1, unsigned char r, unsigned char g, unsigned char b) {
        const int dx = std::abs(x1 - x0);
        const int dy = std::abs(y1 - y0);
        const int sx = x0 < x1 ? 1 : -1;
        const int sy = y0 < y1 ? 1 : -1;
        int err = dx - dy;
        for (;;) {
            pixel(x0, y0, r, g, b);
            if (x0 == x1 && y0 == y1) break;
            const int e2 = 2 * err;
            if (e2 > -dy) {
                err -= dy;
                x0 += sx;
            }
            if (e2 < dx) {
                err += dx;
                y0 += sy;
            }
        }
    }

    void fill(int x, int y, int w, int h, unsigned char r, unsigned char g, unsigned char b) {
        for (int row = y; row < y + h; ++row) {
            for (int col = x; col < x + w; ++col) pixel(col, row, r, g, b);
        }
    }
};

struct Bounds {
    double xmin{0};
    double xmax{1};
    double ymin{0};
    double ymax{1};
};

Bounds boundsOf(const std::vector<Series>& series) {
    Bounds bounds;
    bool any = false;
    for (const Series& seriesOne : series) {
        for (std::size_t i = 0; i < seriesOne.x.size(); ++i) {
            const double x = seriesOne.x[i];
            const double y = seriesOne.y[i];
            if (!any) {
                bounds.xmin = bounds.xmax = x;
                bounds.ymin = bounds.ymax = y;
                any = true;
            } else {
                bounds.xmin = (std::min)(bounds.xmin, x);
                bounds.xmax = (std::max)(bounds.xmax, x);
                bounds.ymin = (std::min)(bounds.ymin, y);
                bounds.ymax = (std::max)(bounds.ymax, y);
            }
        }
    }
    if (bounds.xmax <= bounds.xmin) bounds.xmax = bounds.xmin + 1;
    if (bounds.ymax <= bounds.ymin) bounds.ymax = bounds.ymin + 1;
    return bounds;
}

int mapX(double x, const Bounds& bounds, const Canvas& canvas) {
    const double t = (x - bounds.xmin) / (bounds.xmax - bounds.xmin);
    return kMargin + static_cast<int>(t * (canvas.width - 2 * kMargin));
}

int mapY(double y, const Bounds& bounds, const Canvas& canvas) {
    const double t = (y - bounds.ymin) / (bounds.ymax - bounds.ymin);
    return canvas.height - kMargin - static_cast<int>(t * (canvas.height - 2 * kMargin));
}

void axes(Canvas& canvas) {
    canvas.line(kMargin, kMargin, kMargin, canvas.height - kMargin, 80, 80, 80);
    canvas.line(kMargin, canvas.height - kMargin, canvas.width - kMargin, canvas.height - kMargin, 80, 80, 80);
}

Canvas drawSeries(const std::vector<Series>& series, bool lines, bool bars, bool horizontal) {
    Canvas canvas;
    axes(canvas);
    const Bounds bounds = boundsOf(series);
    const unsigned char colors[3][3] = {{31, 119, 180}, {255, 127, 14}, {44, 160, 44}};
    const int plotWidth = canvas.width - 2 * kMargin;
    for (std::size_t s = 0; s < series.size(); ++s) {
        const auto& color = colors[s % 3];
        const Series& one = series[s];
        if (bars) {
            const int slot = (std::max)(1, plotWidth / static_cast<int>((std::max)(one.x.size(), std::size_t{1}) * (std::max)(series.size(), std::size_t{1})));
            for (std::size_t i = 0; i < one.x.size(); ++i) {
                const int x = mapX(one.x[i], bounds, canvas) + static_cast<int>(s) * slot;
                const int y = mapY(one.y[i], bounds, canvas);
                const int base = mapY(bounds.ymin, bounds, canvas);
                if (horizontal) {
                    canvas.fill((std::min)(base, x), y, std::abs(x - base) + 1, (std::max)(1, slot - 1), color[0], color[1], color[2]);
                } else {
                    canvas.fill(x, (std::min)(base, y), (std::max)(1, slot - 1), std::abs(base - y) + 1, color[0], color[1], color[2]);
                }
            }
            continue;
        }
        int previousX = 0;
        int previousY = 0;
        for (std::size_t i = 0; i < one.x.size(); ++i) {
            const int x = mapX(one.x[i], bounds, canvas);
            const int y = mapY(one.y[i], bounds, canvas);
            if (lines && i > 0) canvas.line(previousX, previousY, x, y, color[0], color[1], color[2]);
            canvas.fill(x - 1, y - 1, 3, 3, color[0], color[1], color[2]);
            previousX = x;
            previousY = y;
        }
    }
    return canvas;
}

Canvas drawGrid(const Value& value, bool fillCells) {
    Canvas canvas;
    axes(canvas);
    double low = value.get(0);
    double high = low;
    for (std::int64_t i = 1; i < value.numel(); ++i) {
        low = (std::min)(low, value.get(i));
        high = (std::max)(high, value.get(i));
    }
    if (high <= low) high = low + 1;
    const int plotW = canvas.width - 2 * kMargin;
    const int plotH = canvas.height - 2 * kMargin;
    for (std::int64_t col = 0; col < value.cols; ++col) {
        for (std::int64_t row = 0; row < value.rows; ++row) {
            const double t = (value.get(row + col * value.rows) - low) / (high - low);
            const auto shade = static_cast<unsigned char>(40 + t * 180);
            const int x = kMargin + static_cast<int>(col * plotW / value.cols);
            const int y = kMargin + static_cast<int>(row * plotH / value.rows);
            const int w = (std::max)(1, static_cast<int>(plotW / value.cols));
            const int h = (std::max)(1, static_cast<int>(plotH / value.rows));
            if (fillCells) canvas.fill(x, y, w, h, shade, static_cast<unsigned char>(80 + shade / 3), 160);
            else canvas.line(x, y, x + w, y + h, 31, 119, 180);
        }
    }
    return canvas;
}

Series indexed(const std::vector<double>& y) {
    Series series;
    series.y = y;
    series.x.resize(y.size());
    for (std::size_t i = 0; i < y.size(); ++i) series.x[i] = static_cast<double>(i + 1);
    return series;
}

std::vector<Series> seriesFromMatrix(const Value& value, bool useColumnAsX) {
    std::vector<Series> series;
    if (useColumnAsX) {
        Series one;
        one.x = column(value, 0);
        one.y = column(value, 1);
        series.push_back(std::move(one));
        return series;
    }
    for (std::int64_t col = 0; col < value.cols; ++col) series.push_back(indexed(column(value, col)));
    return series;
}

std::vector<Series> prepare(const std::string& kind, const std::vector<Value>& args, Value& grid) {
    for (const Value& arg : args) requireNumeric(arg, kind);
    if (kind == "plot") {
        if (args.size() == 1 && isVector(args[0])) return {indexed(elements(args[0]))};
        if (args.size() == 1 && args[0].cols == 2 && args[0].rows >= 2) return seriesFromMatrix(args[0], true);
        if (args.size() == 2 && isVector(args[0]) && isVector(args[1])) {
            if (args[0].numel() != args[1].numel()) fail("plot vectors must have the same length");
            Series series;
            series.x = elements(args[0]);
            series.y = elements(args[1]);
            return {std::move(series)};
        }
        fail("plot needs a vector or an n-by-2 matrix");
    }
    if (kind == "scatter") {
        if (args.size() == 1 && args[0].cols == 2 && args[0].rows >= 1 && args[0].rows != 1) return seriesFromMatrix(args[0], true);
        if (args.size() == 2 && isVector(args[0]) && isVector(args[1])) {
            if (args[0].numel() != args[1].numel()) fail("scatter vectors must have the same length");
            Series series;
            series.x = elements(args[0]);
            series.y = elements(args[1]);
            return {std::move(series)};
        }
        fail("scatter needs two vectors or an n-by-2 matrix");
    }
    if (kind == "scatter3" || kind == "plot3") {
        if (args.size() == 1 && args[0].cols == 3 && args[0].rows >= 1) {
            Series series;
            series.x = column(args[0], 0);
            series.y = column(args[0], 2);
            return {std::move(series)};
        }
        if (args.size() == 3 && isVector(args[0]) && isVector(args[1]) && isVector(args[2])) {
            if (args[0].numel() != args[1].numel() || args[0].numel() != args[2].numel()) {
                fail(kind + " vectors must have the same length");
            }
            Series series;
            series.x = elements(args[0]);
            series.y = elements(args[2]);
            return {std::move(series)};
        }
        fail(kind + " needs three vectors or an n-by-3 matrix");
    }
    if (kind == "bar" || kind == "barh") {
        if (args.size() == 1 && (isVector(args[0]) || (args[0].rows >= 1 && args[0].cols >= 1 && args[0].numel() > 0))) {
            if (isVector(args[0])) return {indexed(elements(args[0]))};
            return seriesFromMatrix(args[0], false);
        }
        fail(kind + " needs a vector or a matrix");
    }
    if (kind == "bar3") {
        if (args.size() == 1 && args[0].rows >= 2 && args[0].cols >= 2) return seriesFromMatrix(args[0], false);
        fail("bar3 needs a matrix");
    }
    if (kind == "histogram") {
        if (args.size() == 1 && isVector(args[0])) {
            const std::vector<double> samples = elements(args[0]);
            double low = samples[0];
            double high = samples[0];
            for (double sample : samples) {
                low = (std::min)(low, sample);
                high = (std::max)(high, sample);
            }
            if (high <= low) high = low + 1;
            constexpr int bins = 16;
            std::vector<double> counts(bins, 0);
            for (double sample : samples) {
                int bin = static_cast<int>((sample - low) / (high - low) * bins);
                if (bin >= bins) bin = bins - 1;
                if (bin < 0) bin = 0;
                counts[static_cast<std::size_t>(bin)] += 1;
            }
            return {indexed(counts)};
        }
        fail("histogram needs a vector");
    }
    if (kind == "surf" || kind == "mesh") {
        if (args.size() == 1 && args[0].rows >= 2 && args[0].cols >= 2) {
            grid = args[0];
            return {};
        }
        fail(kind + " needs a matrix");
    }
    fail("unknown figure " + kind);
}

Figure& findFigure(Session& session, int id) {
    for (Figure& figure : session.figures) {
        if (figure.id == id) return figure;
    }
    fail("that figure is not open in this session");
}

Figure& currentFigure(Session& session) {
    if (session.figures.empty()) fail("this session has no figure");
    return session.figures.back();
}

int figureId(const Value& value) {
    const double number = asNumber(value);
    if (number < 1) fail("figure numbers start at 1");
    return static_cast<int>(number);
}

bool isPdf(const std::string& path) {
    if (path.size() < 4) return false;
    std::string ext = path.substr(path.size() - 4);
    for (char& ch : ext) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return ext == ".pdf";
}

std::uint32_t crc32(const unsigned char* data, std::size_t size) {
    std::uint32_t crc = 0xffffffffu;
    for (std::size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

void appendU32(std::vector<unsigned char>& out, std::uint32_t value) {
    out.push_back(static_cast<unsigned char>((value >> 24) & 255));
    out.push_back(static_cast<unsigned char>((value >> 16) & 255));
    out.push_back(static_cast<unsigned char>((value >> 8) & 255));
    out.push_back(static_cast<unsigned char>(value & 255));
}

void chunk(std::vector<unsigned char>& out, const char* type, const std::vector<unsigned char>& data) {
    appendU32(out, static_cast<std::uint32_t>(data.size()));
    const std::size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    appendU32(out, crc32(out.data() + start, out.size() - start));
}

std::vector<unsigned char> pngBytes(const Figure& figure) {
    std::vector<unsigned char> raw;
    raw.reserve(static_cast<std::size_t>(figure.height) * (1u + static_cast<std::size_t>(figure.width) * 3u));
    for (int y = 0; y < figure.height; ++y) {
        raw.push_back(0);
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(figure.width) * 3u;
        raw.insert(raw.end(), figure.rgb.begin() + static_cast<std::ptrdiff_t>(row),
                   figure.rgb.begin() + static_cast<std::ptrdiff_t>(row + static_cast<std::size_t>(figure.width) * 3u));
    }
    std::uint32_t s1 = 1;
    std::uint32_t s2 = 0;
    for (unsigned char byte : raw) {
        s1 = (s1 + byte) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    const std::uint32_t adler = (s2 << 16) | s1;
    std::vector<unsigned char> zlib;
    zlib.push_back(0x78);
    zlib.push_back(0x01);
    std::size_t offset = 0;
    while (offset < raw.size()) {
        const std::size_t chunkSize = (std::min)(raw.size() - offset, static_cast<std::size_t>(65535));
        const bool last = offset + chunkSize == raw.size();
        zlib.push_back(last ? 1 : 0);
        zlib.push_back(static_cast<unsigned char>(chunkSize & 255));
        zlib.push_back(static_cast<unsigned char>((chunkSize >> 8) & 255));
        const auto negated = static_cast<unsigned>(~static_cast<unsigned>(chunkSize));
        zlib.push_back(static_cast<unsigned char>(negated & 255));
        zlib.push_back(static_cast<unsigned char>((negated >> 8) & 255));
        zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(offset),
                    raw.begin() + static_cast<std::ptrdiff_t>(offset + chunkSize));
        offset += chunkSize;
    }
    appendU32(zlib, adler);
    std::vector<unsigned char> png{137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<unsigned char> ihdr;
    appendU32(ihdr, static_cast<std::uint32_t>(figure.width));
    appendU32(ihdr, static_cast<std::uint32_t>(figure.height));
    ihdr.push_back(8);
    ihdr.push_back(2);
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    chunk(png, "IHDR", ihdr);
    chunk(png, "IDAT", zlib);
    chunk(png, "IEND", {});
    return png;
}

void copyClipboard(const Figure& figure) {
    const std::vector<unsigned char> png = pngBytes(figure);
    const int stride = (figure.width * 3 + 3) & ~3;
    const auto dibBytes = sizeof(BITMAPINFOHEADER) + static_cast<std::size_t>(stride) * static_cast<std::size_t>(figure.height);
    HGLOBAL pngMemory = GlobalAlloc(GMEM_MOVEABLE, png.size());
    HGLOBAL dibMemory = GlobalAlloc(GMEM_MOVEABLE, dibBytes);
    if (pngMemory == nullptr || dibMemory == nullptr) {
        if (pngMemory != nullptr) GlobalFree(pngMemory);
        if (dibMemory != nullptr) GlobalFree(dibMemory);
        fail("copyplot could not allocate clipboard memory");
    }
    void* pngLock = GlobalLock(pngMemory);
    std::memcpy(pngLock, png.data(), png.size());
    GlobalUnlock(pngMemory);
    auto* header = static_cast<BITMAPINFOHEADER*>(GlobalLock(dibMemory));
    std::memset(header, 0, sizeof(BITMAPINFOHEADER));
    header->biSize = sizeof(BITMAPINFOHEADER);
    header->biWidth = figure.width;
    header->biHeight = figure.height;
    header->biPlanes = 1;
    header->biBitCount = 24;
    header->biCompression = BI_RGB;
    header->biSizeImage = static_cast<DWORD>(stride * figure.height);
    auto* pixels = reinterpret_cast<unsigned char*>(header + 1);
    for (int y = 0; y < figure.height; ++y) {
        unsigned char* dest = pixels + static_cast<std::size_t>(figure.height - 1 - y) * static_cast<std::size_t>(stride);
        const unsigned char* src = figure.rgb.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(figure.width) * 3u;
        for (int x = 0; x < figure.width; ++x) {
            dest[x * 3] = src[x * 3 + 2];
            dest[x * 3 + 1] = src[x * 3 + 1];
            dest[x * 3 + 2] = src[x * 3];
        }
    }
    GlobalUnlock(dibMemory);
    bool opened = false;
    for (int attempt = 0; attempt < 50 && !opened; ++attempt) {
        opened = OpenClipboard(nullptr) != FALSE;
        if (!opened) Sleep(50);
    }
    if (!opened) {
        GlobalFree(pngMemory);
        GlobalFree(dibMemory);
        fail("copyplot could not open the clipboard");
    }
    EmptyClipboard();
    const UINT pngFormat = RegisterClipboardFormatW(L"PNG");
    if (pngFormat == 0 || SetClipboardData(pngFormat, pngMemory) == nullptr || SetClipboardData(CF_DIB, dibMemory) == nullptr) {
        CloseClipboard();
        fail("copyplot could not put the chart on the clipboard");
    }
    CloseClipboard();
}

void writePdf(const std::string& path, const Figure& figure) {
    const std::filesystem::path file(path);
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path());
    const std::string content = "q " + std::to_string(figure.width) + " 0 0 " + std::to_string(figure.height) + " 0 0 cm /Im0 Do Q\n";
    std::string pdf = "%PDF-1.4\n%\xE2\xE3\xCF\xD3\n";
    std::vector<std::size_t> offsets;
    auto add = [&](const std::string& body) {
        offsets.push_back(pdf.size());
        pdf += std::to_string(offsets.size()) + " 0 obj\n" + body + "\nendobj\n";
    };
    add("<< /Type /Catalog /Pages 2 0 R >>");
    add("<< /Type /Pages /Count 1 /Kids [3 0 R] >>");
    add("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 " + std::to_string(figure.width) + " " + std::to_string(figure.height) +
        "] /Contents 4 0 R /Resources << /XObject << /Im0 5 0 R >> >> >>");
    add("<< /Length " + std::to_string(content.size()) + " >>\nstream\n" + content + "endstream");
    std::string image = "<< /Type /XObject /Subtype /Image /Width " + std::to_string(figure.width) + " /Height " +
                        std::to_string(figure.height) + " /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length " +
                        std::to_string(figure.rgb.size()) + " >>\nstream\n";
    image.append(reinterpret_cast<const char*>(figure.rgb.data()), figure.rgb.size());
    image += "\nendstream";
    add(image);
    const auto xref = pdf.size();
    pdf += "xref\n0 " + std::to_string(offsets.size() + 1) + "\n";
    pdf += "0000000000 65535 f \n";
    for (std::size_t offset : offsets) {
        char line[32];
        std::snprintf(line, sizeof(line), "%010llu 00000 n \n", static_cast<unsigned long long>(offset));
        pdf += line;
    }
    pdf += "trailer\n<< /Size " + std::to_string(offsets.size() + 1) + " /Root 1 0 R >>\nstartxref\n" + std::to_string(xref) + "\n%%EOF\n";
    std::ofstream out(file, std::ios::binary);
    if (!out) fail("saveplot could not write " + path);
    out.write(pdf.data(), static_cast<std::streamsize>(pdf.size()));
    if (!out) fail("saveplot could not write " + path);
}

}  // namespace

Value makeFigure(Session& session, const std::string& kind, const std::vector<Value>& args) {
    Value grid;
    const std::vector<Series> series = prepare(kind, args, grid);
    Canvas canvas = grid.numel() > 0 ? drawGrid(grid, kind == "surf") : drawSeries(series, kind != "scatter" && kind != "scatter3" && kind != "bar" && kind != "barh" && kind != "bar3" && kind != "histogram",
                                                                                   kind == "bar" || kind == "barh" || kind == "bar3" || kind == "histogram", kind == "barh");
    Figure figure;
    figure.id = session.nextFigure++;
    figure.kind = kind;
    figure.width = canvas.width;
    figure.height = canvas.height;
    figure.rgb = std::move(canvas.rgb);
    session.figures.push_back(std::move(figure));
    return Value::scalar(DType::F64, session.figures.back().id);
}

Value copyPlotFigure(Session& session, const std::vector<Value>& args) {
    if (args.size() > 1) fail("copyplot needs a figure number or no arguments");
    Figure& figure = args.empty() ? currentFigure(session) : findFigure(session, figureId(args[0]));
    copyClipboard(figure);
    return Value::scalar(DType::F64, figure.id);
}

Value savePlotFigure(Session& session, const std::vector<Value>& args) {
    std::string path;
    Figure* figure = nullptr;
    if (args.size() == 1 && args[0].isString) {
        path = args[0].text;
        figure = &currentFigure(session);
    } else if (args.size() == 2 && args[1].isString) {
        path = args[1].text;
        figure = &findFigure(session, figureId(args[0]));
    } else {
        fail("saveplot needs a pdf path");
    }
    if (!isPdf(path)) fail("saveplot writes a .pdf file");
    writePdf(path, *figure);
    return Value::str(path);
}

void closeFigure(Session& session, int id) {
    auto& figures = session.figures;
    figures.erase(std::remove_if(figures.begin(), figures.end(), [id](const Figure& figure) { return figure.id == id; }), figures.end());
}

}  // namespace cudamath
