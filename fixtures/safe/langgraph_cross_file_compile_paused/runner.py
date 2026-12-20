# Pattern: another file compiles the same builder again, and pauses before the shell step too.
# Every compile of the builder pauses there, so the step is reviewed in every graph (D34).
from graph_def import builder

batch_app = builder.compile(interrupt_before=["shell"], checkpointer=None)
