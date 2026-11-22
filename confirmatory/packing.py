"""Exact-token companion inputs. Fail closed if a matched payload cannot be built."""
import math


def encoded(tokenizer,text):
    return tokenizer.encode(text,add_special_tokens=False)


def prefix_exact(tokenizer,text,count):
    if count==0:return ''
    full=encoded(tokenizer,text)
    if len(full.ids)<count:raise ValueError('Insufficient comparator payload')
    end=full.offsets[count-1][1]
    # A clipped WordPiece can retokenize differently. Search neighboring character
    # boundaries, preserving a literal prefix and requiring the measured count.
    candidates=[end]
    left=full.offsets[max(0,count-8)][0]
    right=full.offsets[min(len(full.ids)-1,count+8)][1]
    candidates.extend(sorted(range(left+1,right+1),key=lambda j:(abs(j-end),j)))
    for stop in dict.fromkeys(candidates):
        value=text[:stop]
        if len(encoded(tokenizer,value).ids)==count:return value
    raise ValueError('Cannot construct exact-token literal prefix')


def companion_stream(tokenizer,windows,order,count):
    pieces=[];remaining=count
    for index in order:
        if remaining==0:break
        text=windows[index]['text'];size=len(encoded(tokenizer,text).ids)
        take=min(size,remaining)
        pieces.append((index,prefix_exact(tokenizer,text,take)))
        remaining-=take
    if remaining:raise ValueError('Comparator selected windows have insufficient payload')
    # Select by the specified ranking, then restore source order.
    value='\n'.join(text for _,text in sorted(pieces))
    if len(encoded(tokenizer,value).ids)!=count:
        raise ValueError('Source-token counts changed at a comparator join')
    return value


def joint_pack(tokenizer,streams,count):
    """All streams share cut positions, actual token lengths and number of pairs.

    Prefer a 64-token cut, but retreat to a jointly valid WordPiece boundary.
    The pre-test adapter clarification documents why ceil(count/64) is not
    guaranteed for unaltered source substrings.
    """
    if count==0:return {name:[] for name in streams},{'tokens':0,'units':0,'extra_units':0,'cuts':[]}
    enc={name:encoded(tokenizer,text) for name,text in streams.items()}
    if any(len(e.ids)!=count for e in enc.values()):raise ValueError('Unequal companion payload counts')
    result={name:[] for name in streams};start=0;cuts=[]
    while start<count:
        chosen=None
        for stop in range(min(start+64,count),start,-1):
            if stop<count and any(e.tokens[stop].startswith('##') for e in enc.values()):continue
            pieces={name:text[e.offsets[start][0]:e.offsets[stop-1][1]] for name,text in streams.items() for e in [enc[name]]}
            if all(len(encoded(tokenizer,t).ids)==stop-start for t in pieces.values()):
                chosen=(stop,pieces);break
        if chosen is None:raise ValueError('No joint source-preserving packing boundary within 64 tokens')
        stop,pieces=chosen
        for name,text in pieces.items():result[name].append(text)
        cuts.append(stop);start=stop
    for texts in result.values():
        if sum(len(encoded(tokenizer,t).ids) for t in texts)!=count:raise AssertionError('Packing token invariant')
    return result,{'tokens':count,'units':len(cuts),'extra_units':len(cuts)-math.ceil(count/64),'cuts':cuts}
