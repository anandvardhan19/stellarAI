# Contributing to StellarAI

Thank you for your interest in contributing to StellarAI! This document provides guidelines for contributing to this educational AI framework.

## Code of Conduct

This project adheres to a code of conduct that promotes a welcoming environment for all contributors. Please read and follow our community guidelines.

## Getting Started

### Development Setup

1. **Fork and Clone**
   ```bash
   git clone https://github.com/YOUR_USERNAME/StellarAI.git
   cd StellarAI
   ```

2. **Set Up Environment**
   ```bash
   ./setup.sh
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install Development Dependencies**
   ```bash
   pip install -r requirements-dev.txt
   ```

4. **Verify Installation**
   ```bash
   python -m pytest tests/
   python stellarai_cli.py --help
   ```

## Development Guidelines

### Code Style

- **Python Version**: Python 3.8+
- **Code Style**: Follow PEP 8 with line length of 127 characters
- **Type Hints**: Use type hints for all function parameters and return values
- **Docstrings**: Use NumPy-style docstrings for all public functions and classes

### Educational Focus

This project prioritizes educational value:

- **Clarity over Performance**: Code should be readable and explainable
- **Mathematical Documentation**: Include mathematical formulas in docstrings
- **Step-by-Step Logic**: Break down complex operations into understandable steps
- **Comments**: Explain the "why" behind implementations, not just the "what"

### Architecture Principles

- **Modular Design**: Keep components independent and reusable
- **From Scratch**: Implement core algorithms using NumPy and basic operations
- **Class-Based**: Use classes for neural network components (layers, optimizers, etc.)
- **Functional Core**: Keep mathematical operations as pure functions when possible

## Contributing Process

### 1. Choose an Issue

- Check [Issues](https://github.com/YOUR_USERNAME/StellarAI/issues) for open tasks
- Look for labels: `good-first-issue`, `help-wanted`, `enhancement`
- Comment on the issue to indicate you're working on it

### 2. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/issue-number-description
```

### 3. Make Changes

- Follow the code style guidelines
- Add tests for new functionality
- Update documentation as needed
- Ensure all tests pass

### 4. Test Your Changes

```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_neural_networks.py -v

# Test CLI functionality
python stellarai_cli.py --help
python stellarai_cli.py create-network --input-size 10 --hidden-sizes 5 --output-size 2

# Test web apps
streamlit run stellarai_webapp.py
python flask_app.py
```

### 5. Submit Pull Request

- Push your branch to your fork
- Create a pull request with a clear description
- Link any related issues
- Wait for code review

## Types of Contributions

### 🐛 Bug Fixes
- Fix issues in neural network implementations
- Resolve CLI command problems
- Address web app integration issues

### ✨ New Features
- New neural network architectures (CNN, RNN, etc.)
- Additional optimization algorithms
- New activation functions
- Enhanced visualization tools

### 📚 Documentation
- Improve README and guides
- Add mathematical explanations
- Create tutorial notebooks
- Enhance code comments

### 🧪 Tests
- Add unit tests for core components
- Integration tests for CLI and web apps
- Performance benchmarks
- Edge case testing

### 🎨 Examples
- Industry-specific use cases
- Educational demonstrations
- Comparative algorithm analysis
- Real-world datasets

## Specific Areas for Contribution

### Core Framework
- `src/neural_networks/`: Neural network layers and architectures
- `src/algorithms/`: Optimization and learning algorithms
- `src/utils/`: Utility functions and data processing

### User Interfaces
- `stellarai_cli.py`: Command-line interface enhancements
- `stellarai_webapp.py`: Streamlit web application features
- `flask_app.py`: REST API endpoints

### Examples and Use Cases
- `examples/`: Industry-specific applications
- Business use cases (finance, healthcare, marketing)
- Educational tutorials and comparisons

### Testing and Quality
- `tests/`: Unit and integration tests
- Performance optimization
- Code quality improvements

## Review Process

### Code Review Criteria

- **Correctness**: Does the code work as intended?
- **Clarity**: Is the code easy to understand and well-documented?
- **Testing**: Are there adequate tests for the changes?
- **Educational Value**: Does it help users learn AI concepts?
- **Compatibility**: Does it work with existing components?

### Response Time

- Initial review: Within 48 hours
- Follow-up reviews: Within 24 hours
- Merge timeline: 3-7 days after approval

## Recognition

Contributors will be:
- Listed in the README.md contributors section
- Mentioned in release notes for significant contributions
- Invited to be maintainers for consistent high-quality contributions

## Questions and Support

- **Discussions**: Use GitHub Discussions for general questions
- **Issues**: Create issues for bugs and feature requests
- **Email**: Contact maintainers for sensitive topics

## License

By contributing to StellarAI, you agree that your contributions will be licensed under the same license as the project (MIT License).

---

Thank you for helping make StellarAI a valuable educational resource for the AI community! 🌟
