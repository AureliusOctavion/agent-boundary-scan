# Pattern: another file compiles the same builder again, with no pause. This graph runs the shell
# step on fetched text unreviewed (D34's every-compile rule, across files).
#
# Expected finding: confused-deputy, path fetch -> shell.
from graph_def import builder

unattended_app = builder.compile()
