"""Re-run paired witness checks using the narrower milestone disambiguation."""
from research_rcpsp_milestone_v520 import render
import research_rcpsp_dropped_edges_v518 as auditor
if __name__=='__main__':
    auditor.render=render
    auditor.main()
