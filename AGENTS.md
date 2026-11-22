# Project Guidelines & Conventions

## Code Quality & Architecture
- **Avoid Redundant Defensive Checks**: Do not add defensive `None` checks, fallbacks, or redundant conditionals when the methodology or pipeline architecture guarantees a value is always computed and passed. Rely on invariants established by the calling code rather than introducing clutter.
