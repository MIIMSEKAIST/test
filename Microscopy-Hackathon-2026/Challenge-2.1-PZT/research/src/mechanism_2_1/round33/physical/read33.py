from pathlib import Path
import sys
D=Path(__file__).resolve().parent
R=D.parents[1]/'round32'
sys.path.insert(0,str(R))
from transfer import features,setup,KEY,np,pd,options
if __name__=='__main__':
    g=features(setup())
    g.to_pickle(D/'source.pkl')
    print(g.groupby('field').size())
