# Contributing to Atlas Core

We welcome contributions to Atlas Core! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork:
   ```bash
   git clone https://github.com/yourusername/atlas-core.git
   cd atlas-core
   ```
3. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
4. Install in development mode:
   ```bash
   pip install -e ".[dev]"
   ```

## Development Process

1. Create a new branch for your feature:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes and write tests

3. Run the test suite:
   ```bash
   pytest tests -v
   ```

4. Format your code:
   ```bash
   black src tests
   isort src tests
   ```

5. Check types:
   ```bash
   mypy src
   ```

6. Commit your changes:
   ```bash
   git add .
   git commit -m "Add your feature"
   ```

7. Push and create a pull request

## Code Style

- We use Black for code formatting (line length: 100)
- We use isort for import sorting
- Follow PEP 8 guidelines
- Add type hints where possible
- Write docstrings for all public functions and classes

## Testing

- Write tests for all new features
- Maintain or improve code coverage
- Use pytest for testing
- Use pytest-asyncio for async tests

## Documentation

- Update docstrings for API changes
- Update README.md if adding major features
- Add examples for new functionality
- Update docs/ for significant changes

## Pull Request Guidelines

1. **Title**: Use clear, descriptive titles
2. **Description**: Explain what changes you made and why
3. **Tests**: Ensure all tests pass
4. **Documentation**: Update relevant documentation
5. **Commits**: Keep commits focused and atomic

## Reporting Issues

- Use GitHub Issues for bug reports and feature requests
- Provide clear descriptions and steps to reproduce
- Include relevant system information
- Add code examples when applicable

## Architecture Guidelines

When adding new features:

1. **Modularity**: Keep components loosely coupled
2. **Interfaces**: Define clear interfaces (use ABC when appropriate)
3. **Async First**: Use async/await for I/O operations
4. **Error Handling**: Provide meaningful error messages
5. **Logging**: Add appropriate logging statements
6. **Performance**: Consider performance implications

## Release Process

Maintainers handle releases:

1. Update version in `pyproject.toml`
2. Update CHANGELOG.md
3. Create a git tag: `git tag v0.1.0`
4. Push tag: `git push origin v0.1.0`
5. GitHub Actions handles the rest

## Community

- Be respectful and inclusive
- Help others in discussions
- Share your use cases and experiences
- Contribute to documentation and examples

Thank you for contributing to Atlas Core!