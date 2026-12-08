"""Matched lexical-identity ablation over original V6 TRAIN/development.

Fixed leaves the original vocabulary untouched. Diverse substitutes each
participant consistently within its parent, never reusing a new name within
the seed/split. No held fixture is accessed, and annotations stay identical.
"""
from itertools import product
from random import Random

import vm_neural_transfer_story_frame_data as base

STARTS = {
    'train': ('Aba','Aco','Ado','Afi','Aga','Alo','Ama','Ane','Avo','Bae','Bali','Bana',
              'Bavo','Bel','Bera','Brai','Bri','Cai','Cala','Cara','Caro','Cebo','Celi',
              'Cira','Coda','Dali','Dara','Davo','Dela','Dema','Dera','Dori','Ebo',
              'Eda','Efi','Ega','Eli','Ela','Epo','Erin','Eva','Fala','Fara','Fela',
              'Fena','Fira','Fola','Fora','Gali','Gana','Gema','Gira','Gola','Gora',
              'Haba','Hali','Haro','Hela','Hera','Iba','Ida','Ila','Ima','Iona','Iora'),
    'dev': ('Javen','Juli','Jora','Kaeli','Kalo','Kara','Keri','Kova','Lavi','Leno',
            'Lira','Loa','Lumi','Mali','Maro','Mera','Milo','Naro','Navi','Neri',
            'Olan','Oria','Ravi','Reva','Rina','Rola','Saro','Savi','Sela','Sona'),
}
ENDS = (
    'bali','bari','bel','biri','bora','cari','cel','cena','cora','dali','dari','del','dener',
    'dori','fari','feli','fira','gali','gari','gel','gori','hari','hel','hiri','kali','kari',
    'kel','kiri','kora','lari','lena','leri','lira','lori','mali','mari','meli','mira','mora',
    'nali','nari','nel','neri','nira','nori','peli','pira','poli','rali','rava','rel','rila',
    'rira','sali','sari','sel','sera','siri','sora','tali','tari','tel','tiri','tora','vari',
    'vel','vira','zari','zel','zori',
)


def _pool(split):
    used={n.lower() for names in base.NAMES.values() for group in names for n in group}
    return sorted({a+b for a,b in product(STARTS[split],ENDS) if (a+b).lower() not in used})


def _paired(seed,parents,split,arm):
    if arm not in ('fixed','diverse'):
        raise ValueError('arm must be fixed or diverse')
    rows=(base.training_rows if split=='train' else base.development_rows)(seed,parents)
    if arm=='fixed':
        return rows
    original={n for group in base.NAMES[split] for n in group}
    pool=_pool(split)
    assert set(pool).isdisjoint(_pool('dev' if split=='train' else 'train'))
    rng=Random(f'vm-transfer-renaming/v1/{split}/{seed}')
    rng.shuffle(pool)
    assert rows and len(rows)==2*parents
    cursor=0
    result=[]
    new_seen=set()
    for first,second in zip(rows[::2],rows[1::2]):
        assert first['parent']==second['parent']
        pair=(first,second)
        parsed=[list(base.TOKEN.finditer(r['text'])) for r in pair]
        actors=sorted({m.group() for tokens in parsed for m in tokens if m.group() in original})
        assert len(actors) in (2,3)
        if cursor+len(actors)>len(pool):
            raise ValueError('not enough split-exclusive names for this parent count')
        mapping=dict(zip(actors,pool[cursor:cursor+len(actors)]))
        cursor+=len(actors)
        for row,tokens in zip(pair,parsed):
            text=row['text']
            pieces=[]; offset=0; substituted={}
            for i,match in enumerate(tokens):
                source=match.group()
                if source not in mapping:
                    continue
                pieces.extend((text[offset:match.start()],mapping[source]))
                offset=match.end()
                substituted[i]=mapping[source]
            pieces.append(text[offset:])
            rendered=''.join(pieces)
            before=[m.group() for m in tokens]
            after=base.TOKEN.findall(rendered)
            assert len(before)==len(after)
            assert after==[substituted.get(i,t) for i,t in enumerate(before)]
            assert [t for t in before if t.isdigit()]==[t for t in after if t.isdigit()]
            frame=row['frame_targets']
            for i in frame['question']:
                assert i in substituted
            for arm_key in ('source','target'):
                assert all(i in substituted for ix in frame[arm_key] for i in ix)
            assert rendered not in new_seen
            new_seen.add(rendered)
            result.append(dict(row,text=rendered))
    return result


def training_rows(seed,parents=256,arm='fixed'):
    return _paired(seed,parents,'train',arm)


def development_rows(seed,parents=32,arm='fixed'):
    return _paired(seed,parents,'dev',arm)
