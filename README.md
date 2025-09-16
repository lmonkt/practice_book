# 基于深度学习/LLM的项目设计实战

一本面向初级算法工程师的项目规划实战教程，专注于系统性项目规划能力的培养。

## 📖 关于本书

本教程教授如何将模糊的业务需求转化为清晰的技术方案和可执行的项目计划，涵盖从需求分析到项目复盘的完整生命周期。

## 🚀 快速开始

### 本地预览

1. 安装 Pandoc：
   ```bash
   # Ubuntu/Debian
   sudo apt-get install pandoc

   # macOS
   brew install pandoc

   # Windows
   # 从 https://pandoc.org/installing.html 下载安装
   ```

2. 转换 Markdown 到 HTML：
   ```bash
   # Linux/macOS
   ./convert_to_bash.sh

   # Windows
   .\convert_to_html.ps1
   ```

3. 打开 `html/index.html` 在浏览器中查看

### GitHub Pages 部署

本项目配置了 GitHub Actions 自动部署：
- 推送到 `main` 分支时自动构建并部署到 GitHub Pages
- HTML 文件发布到 `gh-pages` 分支
- 访问：https://[your-username].github.io/[repository-name]

## 📚 章节内容

- **第1章**：需求分析与问题定义
- **第2章**：技术方案设计与架构规划
- **第3章**：数据策略与预处理规划
- **第4章**：模型开发与技术选型
- **第5章**：基础设施与部署规划
- **第6章**：项目时间与资源管理
- **第7章**：测试验证与性能评估
- **第8章**：项目交付与持续迭代
- **第9章**：深度案例分析（三大核心领域）
- **第10章**：高级主题与最佳实践
- **第11章**：多模态项目实践
- **附录**：补充资料与参考

## 🛠️ 技术栈

- **文档转换**: Pandoc
- **部署**: GitHub Pages + GitHub Actions
- **样式**: 自定义 CSS
- **语法高亮**: Pygments

## 📝 开发说明

- 所有内容使用中文编写
- 数学公式使用 LaTeX 格式
- 图表使用 ASCII 字符绘制
- 每章包含练习题和答案（默认折叠）
- 遵循教程写作规范（见 CLAUDE.md）

## 🤝 贡献

欢迎提交 Issue 和 Pull Request 来改进本教程。

## 📄 许可证

本项目采用 MIT 许可证，详见 LICENSE 文件。