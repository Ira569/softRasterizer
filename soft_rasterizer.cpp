/*
 * 软光栅器 (Software Rasterizer)
 * 一个完整的CPU渲染器，包含完整的3D渲染管线
 * 
 * 功能特性：
 * - 3D数学库（向量、矩阵）
 * - MVP变换（模型-视图-投影）
 * - 三角形光栅化（重心坐标）
 * - 深度缓冲（Z-Buffer）
 * - 透视校正插值
 * - BMP图像输出
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>

// ============================================================================
// 数学库
// ============================================================================

struct Vec2 {
    float x, y;
    Vec2() : x(0), y(0) {}
    Vec2(float x, float y) : x(x), y(y) {}
};

struct Vec3 {
    float x, y, z;
    Vec3() : x(0), y(0), z(0) {}
    Vec3(float x, float y, float z) : x(x), y(y), z(z) {}
    
    Vec3 operator+(const Vec3& v) const { return Vec3(x + v.x, y + v.y, z + v.z); }
    Vec3 operator-(const Vec3& v) const { return Vec3(x - v.x, y - v.y, z - v.z); }
    Vec3 operator*(float s) const { return Vec3(x * s, y * s, z * s); }
    Vec3 operator/(float s) const { return Vec3(x / s, y / s, z / s); }
    
    float dot(const Vec3& v) const { return x * v.x + y * v.y + z * v.z; }
    Vec3 cross(const Vec3& v) const {
        return Vec3(y * v.z - z * v.y, z * v.x - x * v.z, x * v.y - y * v.x);
    }
    float length() const { return std::sqrt(x * x + y * y + z * z); }
    Vec3 normalize() const {
        float len = length();
        if (len > 0) return *this / len;
        return *this;
    }
};

struct Vec4 {
    float x, y, z, w;
    Vec4() : x(0), y(0), z(0), w(1) {}
    Vec4(float x, float y, float z, float w = 1) : x(x), y(y), z(z), w(w) {}
    Vec4(const Vec3& v, float w = 1) : x(v.x), y(v.y), z(v.z), w(w) {}
    
    Vec3 toVec3() const { return Vec3(x, y, z); }
    Vec3 perspectiveDivide() const {
        if (w != 0) return Vec3(x / w, y / w, z / w);
        return Vec3(x, y, z);
    }
};

struct Mat4 {
    float m[4][4];
    
    Mat4() {
        memset(m, 0, sizeof(m));
        m[0][0] = m[1][1] = m[2][2] = m[3][3] = 1;
    }
    
    static Mat4 identity() { return Mat4(); }
    
    static Mat4 translation(float x, float y, float z) {
        Mat4 mat;
        mat.m[0][3] = x;
        mat.m[1][3] = y;
        mat.m[2][3] = z;
        return mat;
    }
    
    static Mat4 scale(float x, float y, float z) {
        Mat4 mat;
        mat.m[0][0] = x;
        mat.m[1][1] = y;
        mat.m[2][2] = z;
        return mat;
    }
    
    static Mat4 rotationY(float angle) {
        Mat4 mat;
        float c = std::cos(angle);
        float s = std::sin(angle);
        mat.m[0][0] = c;  mat.m[0][2] = s;
        mat.m[2][0] = -s; mat.m[2][2] = c;
        return mat;
    }
    
    static Mat4 rotationX(float angle) {
        Mat4 mat;
        float c = std::cos(angle);
        float s = std::sin(angle);
        mat.m[1][1] = c; mat.m[1][2] = -s;
        mat.m[2][1] = s; mat.m[2][2] = c;
        return mat;
    }
    
    static Mat4 perspective(float fov, float aspect, float near, float far) {
        Mat4 mat;
        float tanHalfFov = std::tan(fov * 0.5f);
        mat.m[0][0] = 1.0f / (aspect * tanHalfFov);
        mat.m[1][1] = 1.0f / tanHalfFov;
        mat.m[2][2] = -(far + near) / (far - near);
        mat.m[2][3] = -(2.0f * far * near) / (far - near);
        mat.m[3][2] = -1.0f;
        mat.m[3][3] = 0;
        return mat;
    }
    
    static Mat4 lookAt(const Vec3& eye, const Vec3& target, const Vec3& up) {
        Vec3 zAxis = (eye - target).normalize();
        Vec3 xAxis = up.cross(zAxis).normalize();
        Vec3 yAxis = zAxis.cross(xAxis);
        
        Mat4 mat;
        mat.m[0][0] = xAxis.x; mat.m[0][1] = xAxis.y; mat.m[0][2] = xAxis.z;
        mat.m[1][0] = yAxis.x; mat.m[1][1] = yAxis.y; mat.m[1][2] = yAxis.z;
        mat.m[2][0] = zAxis.x; mat.m[2][1] = zAxis.y; mat.m[2][2] = zAxis.z;
        mat.m[0][3] = -xAxis.dot(eye);
        mat.m[1][3] = -yAxis.dot(eye);
        mat.m[2][3] = -zAxis.dot(eye);
        return mat;
    }
    
    Mat4 operator*(const Mat4& other) const {
        Mat4 result;
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                result.m[i][j] = 0;
                for (int k = 0; k < 4; k++) {
                    result.m[i][j] += m[i][k] * other.m[k][j];
                }
            }
        }
        return result;
    }
    
    Vec4 operator*(const Vec4& v) const {
        return Vec4(
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z + m[0][3] * v.w,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z + m[1][3] * v.w,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z + m[2][3] * v.w,
            m[3][0] * v.x + m[3][1] * v.y + m[3][2] * v.z + m[3][3] * v.w
        );
    }
};

// ============================================================================
// 颜色与顶点
// ============================================================================

struct Color {
    uint8_t r, g, b, a;
    Color() : r(0), g(0), b(0), a(255) {}
    Color(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) : r(r), g(g), b(b), a(a) {}
    
    static Color red() { return Color(255, 0, 0); }
    static Color green() { return Color(0, 255, 0); }
    static Color blue() { return Color(0, 0, 255); }
    static Color white() { return Color(255, 255, 255); }
    static Color black() { return Color(0, 0, 0); }
    static Color yellow() { return Color(255, 255, 0); }
    static Color cyan() { return Color(0, 255, 255); }
    static Color magenta() { return Color(255, 0, 255); }
    
    Color operator*(float s) const {
        return Color(
            (uint8_t)std::min(255.0f, r * s),
            (uint8_t)std::min(255.0f, g * s),
            (uint8_t)std::min(255.0f, b * s),
            a
        );
    }
    
    Color operator+(const Color& c) const {
        return Color(
            (uint8_t)std::min(255, (int)r + c.r),
            (uint8_t)std::min(255, (int)g + c.g),
            (uint8_t)std::min(255, (int)b + c.b),
            a
        );
    }
};

struct Vertex {
    Vec3 position;
    Color color;
    Vec2 texCoord;
    Vec3 normal;
    
    Vertex() {}
    Vertex(const Vec3& pos, const Color& col = Color::white()) 
        : position(pos), color(col), texCoord(0, 0), normal(0, 0, 1) {}
    Vertex(const Vec3& pos, const Vec2& uv, const Color& col = Color::white()) 
        : position(pos), color(col), texCoord(uv), normal(0, 0, 1) {}
};

struct VertexOut {
    Vec4 position;      // 裁剪空间位置
    Color color;
    Vec2 texCoord;
    Vec3 normal;
    Vec3 worldPos;
    float invW;         // 用于透视校正插值
};

// ============================================================================
// 帧缓冲区
// ============================================================================

class FrameBuffer {
public:
    int width, height;
    std::vector<Color> colorBuffer;
    std::vector<float> depthBuffer;
    
    FrameBuffer(int w, int h) : width(w), height(h) {
        colorBuffer.resize(w * h);
        depthBuffer.resize(w * h);
        clear();
    }
    
    void clear(const Color& color = Color::black()) {
        std::fill(colorBuffer.begin(), colorBuffer.end(), color);
        std::fill(depthBuffer.begin(), depthBuffer.end(), 1.0f);
    }
    
    void setPixel(int x, int y, const Color& color, float depth) {
        if (x < 0 || x >= width || y < 0 || y >= height) return;
        int idx = y * width + x;
        if (depth < depthBuffer[idx]) {
            depthBuffer[idx] = depth;
            colorBuffer[idx] = color;
        }
    }
    
    Color getPixel(int x, int y) const {
        if (x < 0 || x >= width || y < 0 || y >= height) return Color::black();
        return colorBuffer[y * width + x];
    }
    
    // 保存为BMP文件
    void saveBMP(const char* filename) const {
        std::ofstream file(filename, std::ios::binary);
        if (!file) {
            std::cerr << "无法创建文件: " << filename << std::endl;
            return;
        }
        
        int rowSize = ((width * 3 + 3) / 4) * 4;
        int imageSize = rowSize * height;
        int fileSize = 54 + imageSize;
        
        // BMP文件头
        uint8_t header[54] = {
            'B', 'M',
            (uint8_t)(fileSize & 0xFF), (uint8_t)((fileSize >> 8) & 0xFF),
            (uint8_t)((fileSize >> 16) & 0xFF), (uint8_t)((fileSize >> 24) & 0xFF),
            0, 0, 0, 0,
            54, 0, 0, 0,
            40, 0, 0, 0,
            (uint8_t)(width & 0xFF), (uint8_t)((width >> 8) & 0xFF),
            (uint8_t)((width >> 16) & 0xFF), (uint8_t)((width >> 24) & 0xFF),
            (uint8_t)(height & 0xFF), (uint8_t)((height >> 8) & 0xFF),
            (uint8_t)((height >> 16) & 0xFF), (uint8_t)((height >> 24) & 0xFF),
            1, 0, 24, 0, 0, 0, 0, 0,
            (uint8_t)(imageSize & 0xFF), (uint8_t)((imageSize >> 8) & 0xFF),
            (uint8_t)((imageSize >> 16) & 0xFF), (uint8_t)((imageSize >> 24) & 0xFF),
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        };
        
        file.write((char*)header, 54);
        
        std::vector<uint8_t> row(rowSize);
        for (int y = height - 1; y >= 0; y--) {
            std::fill(row.begin(), row.end(), 0);
            for (int x = 0; x < width; x++) {
                Color c = colorBuffer[y * width + x];
                row[x * 3 + 0] = c.b;  // B
                row[x * 3 + 1] = c.g;  // G
                row[x * 3 + 2] = c.r;  // R
            }
            file.write((char*)row.data(), rowSize);
        }
        
        file.close();
        std::cout << "图像已保存: " << filename << std::endl;
    }
};

// ============================================================================
// 光栅化器
// ============================================================================

class Rasterizer {
public:
    FrameBuffer* framebuffer;
    Mat4 modelMatrix;
    Mat4 viewMatrix;
    Mat4 projectionMatrix;
    Mat4 mvpMatrix;
    
    Rasterizer(FrameBuffer* fb) : framebuffer(fb) {
        updateMVPMatrix();
    }
    
    void setModelMatrix(const Mat4& mat) {
        modelMatrix = mat;
        updateMVPMatrix();
    }
    
    void setViewMatrix(const Mat4& mat) {
        viewMatrix = mat;
        updateMVPMatrix();
    }
    
    void setProjectionMatrix(const Mat4& mat) {
        projectionMatrix = mat;
        updateMVPMatrix();
    }
    
    void updateMVPMatrix() {
        mvpMatrix = projectionMatrix * viewMatrix * modelMatrix;
    }
    
    // 顶点处理
    VertexOut processVertex(const Vertex& v) {
        VertexOut out;
        Vec4 worldPos = modelMatrix * Vec4(v.position);
        out.worldPos = worldPos.toVec3();
        out.position = mvpMatrix * Vec4(v.position);
        out.color = v.color;
        out.texCoord = v.texCoord;
        out.normal = v.normal;
        out.invW = 1.0f / out.position.w;
        return out;
    }
    
    // 绘制三角形
    void drawTriangle(const Vertex& v0, const Vertex& v1, const Vertex& v2) {
        // 顶点处理
        VertexOut out0 = processVertex(v0);
        VertexOut out1 = processVertex(v1);
        VertexOut out2 = processVertex(v2);
        
        // 透视除法，转换到NDC空间
        Vec3 ndc0 = out0.position.perspectiveDivide();
        Vec3 ndc1 = out1.position.perspectiveDivide();
        Vec3 ndc2 = out2.position.perspectiveDivide();
        
        // 视口变换
        float hw = framebuffer->width * 0.5f;
        float hh = framebuffer->height * 0.5f;
        
        float x0 = (ndc0.x + 1.0f) * hw;
        float y0 = (ndc0.y + 1.0f) * hh;
        float x1 = (ndc1.x + 1.0f) * hw;
        float y1 = (ndc1.y + 1.0f) * hh;
        float x2 = (ndc2.x + 1.0f) * hw;
        float y2 = (ndc2.y + 1.0f) * hh;
        
        // 计算包围盒
        int minX = (int)std::max(0.0f, std::min({x0, x1, x2}));
        int minY = (int)std::max(0.0f, std::min({y0, y1, y2}));
        int maxX = (int)std::min((float)framebuffer->width - 1, std::max({x0, x1, x2}) + 1);
        int maxY = (int)std::min((float)framebuffer->height - 1, std::max({y0, y1, y2}) + 1);
        
        // 三角形面积（用于重心坐标）
        float denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if (std::abs(denom) < 1e-6f) return;  // 退化三角形
        
        // 遍历像素
        for (int y = minY; y <= maxY; y++) {
            for (int x = minX; x <= maxX; x++) {
                float px = x + 0.5f;
                float py = y + 0.5f;
                
                // 计算重心坐标
                float w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom;
                float w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom;
                float w2 = 1.0f - w0 - w1;
                
                // 检查是否在三角形内
                if (w0 < 0 || w1 < 0 || w2 < 0) continue;
                
                // 透视校正插值深度
                float z = w0 * ndc0.z + w1 * ndc1.z + w2 * ndc2.z;
                if (z < -1.0f || z > 1.0f) continue;
                
                // 透视校正插值颜色
                float invW = w0 * out0.invW + w1 * out1.invW + w2 * out2.invW;
                float corrW = 1.0f / invW;
                
                float r = (w0 * out0.color.r * out0.invW + w1 * out1.color.r * out1.invW + w2 * out2.color.r * out2.invW) * corrW;
                float g = (w0 * out0.color.g * out0.invW + w1 * out1.color.g * out1.invW + w2 * out2.color.g * out2.invW) * corrW;
                float b = (w0 * out0.color.b * out0.invW + w1 * out1.color.b * out1.invW + w2 * out2.color.b * out2.invW) * corrW;
                
                Color finalColor(
                    (uint8_t)std::min(255.0f, std::max(0.0f, r)),
                    (uint8_t)std::min(255.0f, std::max(0.0f, g)),
                    (uint8_t)std::min(255.0f, std::max(0.0f, b))
                );
                
                // 简单的光照计算
                Vec3 normal = (v0.normal * w0 + v1.normal * w1 + v2.normal * w2).normalize();
                Vec3 lightDir = Vec3(0.5f, 0.5f, 1.0f).normalize();
                float diff = std::max(0.0f, normal.dot(lightDir));
                float ambient = 0.3f;
                float lighting = ambient + diff * (1.0f - ambient);
                
                finalColor = finalColor * lighting;
                
                framebuffer->setPixel(x, y, finalColor, z);
            }
        }
    }
    
    // 绘制网格（用于线框模式）
    void drawLine(int x0, int y0, int x1, int y1, const Color& color) {
        int dx = std::abs(x1 - x0);
        int dy = std::abs(y1 - y0);
        int sx = (x0 < x1) ? 1 : -1;
        int sy = (y0 < y1) ? 1 : -1;
        int err = dx - dy;
        
        while (true) {
            framebuffer->setPixel(x0, y0, color, 0);
            if (x0 == x1 && y0 == y1) break;
            int e2 = 2 * err;
            if (e2 > -dy) { err -= dy; x0 += sx; }
            if (e2 < dx) { err += dx; y0 += sy; }
        }
    }
};

// ============================================================================
// 网格数据
// ============================================================================

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<int> indices;
    
    void addCube(float size = 1.0f) {
        float s = size * 0.5f;
        
        // 立方体8个顶点
        Vec3 positions[8] = {
            Vec3(-s, -s, -s), Vec3(s, -s, -s), Vec3(s, s, -s), Vec3(-s, s, -s),
            Vec3(-s, -s, s),  Vec3(s, -s, s),  Vec3(s, s, s),  Vec3(-s, s, s)
        };
        
        Color colors[6] = {
            Color::red(), Color::green(), Color::blue(),
            Color::yellow(), Color::cyan(), Color::magenta()
        };
        
        Vec3 normals[6] = {
            Vec3(0, 0, -1), Vec3(0, 0, 1), Vec3(-1, 0, 0),
            Vec3(1, 0, 0),  Vec3(0, -1, 0), Vec3(0, 1, 0)
        };
        
        // 6个面，每个面2个三角形
        int faceIndices[6][4] = {
            {0, 1, 2, 3},  // 前
            {4, 7, 6, 5},  // 后
            {0, 4, 5, 1},  // 底
            {2, 6, 7, 3},  // 顶
            {0, 3, 7, 4},  // 左
            {1, 5, 6, 2}   // 右
        };
        
        int baseIdx = vertices.size();
        
        for (int f = 0; f < 6; f++) {
            // 第一个三角形
            vertices.push_back(Vertex(positions[faceIndices[f][0]], colors[f]));
            vertices[vertices.size()-1].normal = normals[f];
            vertices.push_back(Vertex(positions[faceIndices[f][1]], colors[f]));
            vertices[vertices.size()-1].normal = normals[f];
            vertices.push_back(Vertex(positions[faceIndices[f][2]], colors[f]));
            vertices[vertices.size()-1].normal = normals[f];
            
            // 第二个三角形
            vertices.push_back(Vertex(positions[faceIndices[f][0]], colors[f]));
            vertices[vertices.size()-1].normal = normals[f];
            vertices.push_back(Vertex(positions[faceIndices[f][2]], colors[f]));
            vertices[vertices.size()-1].normal = normals[f];
            vertices.push_back(Vertex(positions[faceIndices[f][3]], colors[f]));
            vertices[vertices.size()-1].normal = normals[f];
        }
    }
    
    void addTriangle(const Vec3& v0, const Vec3& v1, const Vec3& v2, const Color& color) {
        vertices.push_back(Vertex(v0, color));
        vertices.push_back(Vertex(v1, color));
        vertices.push_back(Vertex(v2, color));
    }
};

// ============================================================================
// 主程序
// ============================================================================

int main() {
    const int WIDTH = 800;
    const int HEIGHT = 600;
    
    std::cout << "=== 软光栅器 (Software Rasterizer) ===" << std::endl;
    std::cout << "分辨率: " << WIDTH << "x" << HEIGHT << std::endl;
    
    // 创建帧缓冲区
    FrameBuffer fb(WIDTH, HEIGHT);
    
    // 创建光栅化器
    Rasterizer rasterizer(&fb);
    
    // 设置相机
    Vec3 cameraPos(3, 3, 5);
    Vec3 target(0, 0, 0);
    Vec3 up(0, 1, 0);
    rasterizer.setViewMatrix(Mat4::lookAt(cameraPos, target, up));
    
    // 设置投影矩阵
    float fov = 3.14159f / 4.0f;  // 45度
    float aspect = (float)WIDTH / HEIGHT;
    rasterizer.setProjectionMatrix(Mat4::perspective(fov, aspect, 0.1f, 100.0f));
    
    // 创建场景
    Mesh mesh;
    mesh.addCube(1.5f);
    
    // 渲染多个旋转的立方体
    float angles[] = {0.0f, 0.5f, 1.0f};
    Vec3 positions[] = {
        Vec3(-1.5f, 0, 0),
        Vec3(0, 0, 0),
        Vec3(1.5f, 0, 0)
    };
    
    for (int i = 0; i < 3; i++) {
        // 设置模型矩阵
        Mat4 model = Mat4::translation(positions[i].x, positions[i].y, positions[i].z);
        model = model * Mat4::rotationY(angles[i] + 0.5f);
        model = model * Mat4::rotationX(0.3f);
        rasterizer.setModelMatrix(model);
        
        // 绘制所有三角形
        for (size_t j = 0; j < mesh.vertices.size(); j += 3) {
            rasterizer.drawTriangle(
                mesh.vertices[j],
                mesh.vertices[j + 1],
                mesh.vertices[j + 2]
            );
        }
    }
    
    // 保存结果
    fb.saveBMP("output.bmp");
    
    std::cout << "渲染完成！" << std::endl;
    std::cout << "查看 output.bmp 文件查看结果" << std::endl;
    
    return 0;
}
