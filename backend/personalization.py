"""Explainable browser-profile re-ranking. Never uses relevance judgments."""
import re, math
from collections import Counter

CATEGORIES={
 'technology': 'computer laptop desktop pc cpu ryzen intel gaming keyboard mouse trackpad iphone samsung phone smartphone tablet usb bluetooth wireless speaker audio stereo headphones headset charger charging tv monitor console electronics wifi camera'.split(),
 'home': 'home decor bedroom living kitchen bathroom shelf shelves shelving cabinet furniture table lamp lamps lighting light curtains rug pillow sofa couch storage wall dining wood wooden mug coffee pan cookware'.split(),
 'toys': 'toy toys plush stuffed puzzle doll dolls kids children baby toddler playset disney barbie game games bath rubber ducky figure costume'.split(),
 'pets': 'pet pets dog dogs cat cats puppy kitten treats chew chews jerky feeding feeder bird veterinary leash collar'.split(),
 'outdoors': 'camping hiking outdoor outdoors tent lantern fishing sports running bike bicycle golf waterproof backpack travel garden'.split(),
 'fashion': 'fashion women womens men mens clothing shirt shirts dress bracelet earrings watch jewelry shoes boots socks belt handbag wallet'.split(),
}
PRESETS={'neutral':None,'technology':'technology','home':'home','toys':'toys','pets':'pets','outdoors':'outdoors','fashion':'fashion','adaptive':None}
LABELS={'neutral':'Neutral · no personalization','technology':'Alex · Technology','home':'Sam · Home & living','toys':'Jamie · Toys & family','pets':'Taylor · Pets','outdoors':'Morgan · Outdoors','fashion':'Casey · Fashion','adaptive':'My profile · history only'}

def evidence(text):
    words=set(re.findall(r'[^\W_]+',str(text).casefold()))
    return {cat:len(words.intersection(terms)) for cat,terms in CATEGORIES.items()}

def distribution(text):
    hits=evidence(text);total=sum(hits.values());return {k:v/total for k,v in hits.items()} if total else {}

def profile_vector(profile,history):
    if profile not in PRESETS:raise ValueError('Unknown search profile.')
    if profile=='neutral':return {}
    if not isinstance(history,list) or len(history)>30 or any(not isinstance(x,str) or len(x)>500 for x in history):raise ValueError('Invalid profile history.')
    weights=Counter()
    if PRESETS[profile]:weights[PRESETS[profile]]=3.0
    for text in history:weights.update(distribution(text))
    total=sum(weights.values());return {k:v/total for k,v in weights.items() if v>0} if total else {}

def rerank(ids,scores,docs,profile='neutral',history=None,alpha=.35):
    if not isinstance(alpha,(int,float)) or not math.isfinite(alpha) or not 0<=alpha<=.6:raise ValueError('Profile weight must be between 0 and 0.6.')
    vec=profile_vector(profile,history or []);alpha=float(alpha) if vec else 0.0
    if not ids:return [],{},vec,alpha
    values=[float(scores[d]) for d in ids]
    if not all(map(math.isfinite,values)):raise ValueError('Invalid ranking scores.')
    low,high=min(values),max(values);details={}
    for i,d in enumerate(ids,1):
        q=(float(scores[d])-low)/(high-low) if high>low else 1.0
        # Title-based affinity; each category's distinct keyword count is normalized.
        dv=distribution(docs[d]['title']);p=sum(v*dv.get(k,0) for k,v in vec.items())
        details[d]={'base_rank':i,'reranker_score':float(scores[d]),'query_score':q,'profile_score':p,'personalized_score':(1-alpha)*q+alpha*p,'document_interests':dv}
    ordered=sorted(ids,key=lambda d:-details[d]['personalized_score']) if alpha else list(ids)
    return ordered,details,vec,alpha
