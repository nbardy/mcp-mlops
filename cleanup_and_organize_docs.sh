#!/bin/bash
# Documentation Cleanup and Organization Script
# Run after: git commit -m "Complete: 150k token documentation series"

set -e

echo "📁 Creating documentation structure..."

# Create directories
mkdir -p docs/{reflections,guides,patterns,archive/project_specific,specialized}

echo "📚 Moving comprehensive documentation series..."

# Move core analysis (reflections)
mv REFLECTION_01_PATTERN_DISCOVERY.md docs/reflections/ 2>/dev/null || true
mv REFLECTION_02_ARCHITECTURE_ANALYSIS.md docs/reflections/ 2>/dev/null || true
mv REFLECTION_03_INTEGRATION_PATTERNS.md docs/reflections/ 2>/dev/null || true
mv REFLECTION_04_BEST_PRACTICES.md docs/reflections/ 2>/dev/null || true
mv REFLECTION_05_UNIFICATION_STRATEGY.md docs/reflections/ 2>/dev/null || true

# Move implementation guides
mv DRAFT_01_EXECUTIVE_SUMMARY_AND_IMPLEMENTATION.md docs/guides/ 2>/dev/null || true
mv DRAFT_02_TESTING_PLAYBOOK.md docs/guides/ 2>/dev/null || true
mv DRAFT_03_MASTER_PLAYBOOK.md docs/guides/ 2>/dev/null || true

# Move pattern documentation
mv MASTER_PATTERN_DOCUMENTATION.md docs/patterns/ 2>/dev/null || true

# Move navigation guide
mv COMPREHENSIVE_DOCUMENTATION_COMPLETE.md docs/00_START_HERE.md 2>/dev/null || true

echo "🗄️ Archiving obsolete documentation..."

# Archive obsolete summaries
mv CLEANUP_HANDOFF.md docs/archive/ 2>/dev/null || true
mv CLEANUP_SUMMARY.md docs/archive/ 2>/dev/null || true
mv UPDATES_SUMMARY.md docs/archive/ 2>/dev/null || true
mv IMPLEMENTATION_SUMMARY.md docs/archive/ 2>/dev/null || true
mv BACKEND_CHANGES_SUMMARY.md docs/archive/ 2>/dev/null || true
mv COMPREHENSIVE_CODE_ANALYSIS.md docs/archive/ 2>/dev/null || true
mv ULTRATHINK_SUMMARY.md docs/archive/ 2>/dev/null || true

# Archive project-specific docs
mv DIT_PROJECT_SUMMARY.md docs/archive/project_specific/ 2>/dev/null || true
mv dit_technical_notes.md docs/archive/project_specific/ 2>/dev/null || true
mv FIT_INTEGRATION_SUMMARY.md docs/archive/project_specific/ 2>/dev/null || true
mv FIT_TASK1_ROPE_COMPLETION.md docs/archive/project_specific/ 2>/dev/null || true
mv JULIA_DATASET_SIMPLIFICATION.md docs/archive/project_specific/ 2>/dev/null || true
mv BACKEND_WIRING_IMPLEMENTATION.md docs/archive/project_specific/ 2>/dev/null || true

echo "🔬 Moving specialized documentation..."

# Move specialized docs (keep accessible but organized)
mv MATHEMATICAL_ANALYSIS.md docs/specialized/ 2>/dev/null || true
mv FRACTAL_OPTIMIZATION_GUIDE.md docs/specialized/ 2>/dev/null || true
mv PIXEL_SPACE_LOSS_ARCHITECTURE.md docs/specialized/ 2>/dev/null || true
mv BENCHMARK_ARCHITECTURE_DECISION.md docs/specialized/ 2>/dev/null || true
mv LESSONS_LEARNED.md docs/specialized/ 2>/dev/null || true
mv MAINTENANCE_GUIDE.md docs/specialized/ 2>/dev/null || true

echo "📝 Keeping at root: README.md, CONTRIBUTING.md, HANDOFF_NOTES.md..."
# These stay at root (no action needed)

echo "✅ Documentation organization complete!"
echo ""
echo "📊 New structure:"
echo "mlops_mcp/"
echo "├── docs/"
echo "│   ├── 00_START_HERE.md          (Navigation guide)"
echo "│   ├── reflections/              (5 deep analysis docs)"
echo "│   ├── guides/                   (3 implementation guides)"
echo "│   ├── patterns/                 (Master pattern doc)"
echo "│   ├── specialized/              (Math, optimization, etc.)"
echo "│   └── archive/                  (Old docs)"
echo "├── README.md                     (Main entry)"
echo "├── CONTRIBUTING.md               (Contributor guide)"
echo "└── HANDOFF_NOTES.md              (This handoff)"
echo ""
echo "Next steps:"
echo "1. Review: cat docs/00_START_HERE.md"
echo "2. Read: cat docs/guides/DRAFT_01_EXECUTIVE_SUMMARY_AND_IMPLEMENTATION.md | head -100"
echo "3. Decide: Go/No-Go on 12-week plan"
echo "4. Commit: git add docs/ && git commit -m 'Organize documentation structure'"
