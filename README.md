# Adobe 1-B

## Table of Contents

- [Adobe 1-B](#adobe-1-b)
  - [Table of Contents](#table-of-contents)
  - [Overview](#overview)
    - [Core Capabilities](#core-capabilities)
  - [Key Features](#key-features)
  - [System Requirements](#system-requirements)
    - [Minimum Requirements](#minimum-requirements)
  - [Installation](#installation)
  - [Usage](#usage)
    - [Docker Build](#docker-build)
    - [Docker Run](#docker-run)
  - [Input Format](#input-format)
    - [Required Parameters](#required-parameters)
  - [Output Format](#output-format)
  - [Supported Personas](#supported-personas)
    - [Academic \& Research](#academic--research)
    - [Financial \& Investment](#financial--investment)
    - [Business \& Consulting](#business--consulting)
    - [Technical \& Engineering](#technical--engineering)
    - [Healthcare \& Medical](#healthcare--medical)
    - [Legal \& Compliance](#legal--compliance)
    - [Other Professional Roles](#other-professional-roles)
  - [Project Structure](#project-structure)
  - [Performance Metrics](#performance-metrics)
    - [Performance Grades](#performance-grades)
    - [Quick Reference](#quick-reference)

## Overview

A robust solution for generating personalized advisory content for over 30 different professional personas from a set of PDF documents. The system processes multiple documents and creates tailored analytical content based on user-specific job requirements and persona characteristics.
This is a submission for the Adobe Hackathon Challenge 1B.

Team Details:

1. [Akash Tripathi](https://www.linkedin.com/in/akashtripathi122004/)
2. [Arihant Yadav](https://www.linkedin.com/in/arihant-yadav-07a7a5289/)
3. [Nilanjan Mitra](https://www.linkedin.com/in/nilanjanbmitra/)

For a detailed explanation of approach used, see APPROACH.md

### Core Capabilities

- **Multi-Document Processing**: Simultaneously processes PDF, TXT, DOC, and DOCX files
- **Persona-Adaptive Content Generation**: Tailors output for 30+ professional roles
- **Advanced Anti-Repetition Engine**: Ensures unique content generation with semantic fingerprinting
- **Multi-Dimensional Content Analysis**: 8-dimensional ranking system for content quality
- **Intelligent Content Synthesis**: Context-aware narrative generation

## Key Features

- **Advanced Anti-Repetition Engine** with semantic fingerprinting
- **Universal Generic Framework** supporting any domain
- **Multi-Dimensional Content Analysis** (8 ranking dimensions)
- **Intelligent Narrative Synthesis** with context awareness
- **Explainable AI Rankings** with full transparency
- **Persona-Adaptive Weighting** and processing
- **Enhanced Quality Filtering** with lenient thresholds
- **Comprehensive Error Recovery** and resilience
- **Real-time Performance Monitoring**
- **Parallel Processing** capabilities

## System Requirements

### Minimum Requirements

- **Python**: 3.8 or higher (3.11+ recommended)
- **Memory**: 512 MB available RAM
- **Storage**: 100 MB free disk space
- **Operating System**: Windows 10+, macOS 10.14+, or Linux

## Installation

You need to have the following installed:

1. [uv](https://docs.astral.sh/uv/)
2. [python](https://www.python.org/)

For installing dependencies and running the project:

```bash
uv run poe setup
uv run poe start
```

## Usage

### Docker Build

```bash
docker build --platform linux/amd64 -t pdf-inference .
```

### Docker Run

```bash
docker run --rm \
--platform linux/amd64 \
-v $(pwd)/data/input:/app/data/input:ro \
-v $(pwd)/data/output:/app/data/output \
--network none \
--memory=16g \
--cpus=8 \
pdf-inference
```

## Input Format

The system accepts JSON input files with the following structure with the associated PDF files placed alongside the input JONS file in the `data/input/` directory:

```json
{
  "persona": "Investment Analyst",
  "job_to_be_done": "Analyze market trends and investment opportunities in the technology sector",
  "documents": [
    { "filename": "market_report.pdf" },
    { "filename": "financial_statements.xlsx" },
    { "filename": "industry_analysis.docx" }
  ]
}
```

### Required Parameters

| Parameter        | Type   | Description                                  |
| :--------------- | :----- | :------------------------------------------- |
| `persona`        | String | Target user persona (see supported personas) |
| `job_to_be_done` | String | Detailed description of the task/objective   |
| `documents`      | Array  | List of document objects with filename/path  |

## Output Format

The system generates comprehensive JSON output with the following structure and saves them to `data/output`:

```json
{
  "metadata": {
    "processing_timestamp": "2025-01-XX",
    "persona": "Investment Analyst",
    "enhanced_job_analysis": {...},
    "performance_report": {...}
  },
  "extracted_sections": [...],
  "subsection_analysis": [...]
}
```

## Supported Personas

### Academic \& Research

- Researcher, Graduate Research Student, Postdoctoral Researcher, Clinical Researcher
- Student, Undergraduate Chemistry Student, Academic Advisor, Science Communicator

### Financial \& Investment

- Investment Analyst, Portfolio Manager, Risk Analyst, Venture Capitalist
- Hedge Fund Manager, Financial Advisor, Quantitative Analyst, Biotech Analyst

### Business \& Consulting

- Business Analyst, Management Consultant, Strategy Consultant
- Operations Manager, Market Researcher, Entrepreneur

### Technical \& Engineering

- IT Professional, Engineer, Technical Writer, Data Scientist

### Healthcare \& Medical

- Doctor, Pharmaceutical Scientist, Clinical Researcher

### Legal \& Compliance

- Lawyer, Compliance Officer, Regulatory Affairs Specialist

### Other Professional Roles

- HR Professional, Marketing Professional, Travel Planner

## Project Structure

```
enhanced-universal-expert-pipeline/
├── src/
│   ├── main.py                 # Main pipeline entry point
│   └── preprocessing.py        # Document preprocessing
├── models/
│   └── offline_analyzer.py     # Core analysis engine
├── data/
│   ├── input/                  # Input documents
│   └── output/                 # Generated results
├── logs/                       # Processing logs
├── requirements.txt
├── pyproject.toml
├── uv.lock
└── README.md
```

## Performance Metrics

- **Processing Speed**: 1-3 sections per second
- **Quality Scores**: 0.8+ average relevance for high-quality matches
- **Success Rate**: 95%+ content generation success
- **Memory Usage**: 200-500 MB during processing

### Performance Grades

- **A+**: < 30s processing, high quality output
- **A**: < 60s processing, good quality output
- **B**: < 120s processing, acceptable quality

### Quick Reference

```bash
# Run the pipeline
uv run poe start

# Expected output
SUCCESS: Output file generated successfully
Processing time: 45.2s | Sections: 8 | Subsections: 8
Output saved to: data/output/result.json
```
