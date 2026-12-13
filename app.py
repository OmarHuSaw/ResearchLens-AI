from pathlib import Path
import time, hashlib
import pandas as pd
import streamlit as st
from researchlens import SOURCES, EMBED, RERANK, LLM, ABSTAIN, Retrieval, chunk_pdf, generate

ROOT=Path(__file__).resolve().parent; RESULTS=ROOT/'results'
st.set_page_config(page_title='ResearchLens AI',page_icon='🔎',layout='wide')
st.title('ResearchLens AI')
st.caption('Evidence-based document intelligence | Hybrid retrieval · Qwen 3B · Research prototype')

@st.cache_resource(show_spinner=False)
def embedding_model(device):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED,device=device)

@st.cache_resource(show_spinner=False)
def rank_model(device):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK,device=device)

@st.cache_resource(show_spinner=False)
def language_model(device):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(LLM)
    model=AutoModelForCausalLM.from_pretrained(LLM,torch_dtype=torch.float16 if device=='cuda' else torch.float32,low_cpu_mem_usage=True).to(device).eval()
    return tok,model

@st.cache_data(show_spinner=False)
def demo_docs():
    import requests
    docs=[]
    for key,(title,aid) in SOURCES.items():
        url=f'https://arxiv.org/pdf/{aid}'
        r=requests.get(url,timeout=90,headers={'User-Agent':'ResearchLens educational demo/1.0'}); r.raise_for_status()
        if not r.content.startswith(b'%PDF'): raise ValueError(f'Not a PDF: {title}')
        docs.append((key,title,url,r.content))
    return docs

with st.sidebar:
    st.header('Document collection')
    st.caption('Documents are indexed in this session. First use downloads pretrained models. No paid API.')
    import torch
    device='cuda' if torch.cuda.is_available() else 'cpu'
    st.write(f'Inference device: {device.upper()}')
    if device=='cpu': st.warning('Retrieval works on CPU; 3B generation may be slow and requires substantial RAM (FP32 weights alone ~12 GB). Use GPU/Colab if memory is limited.')
    mode=st.radio('Source',['Four benchmark papers','Upload PDFs'])
    uploads=st.file_uploader('PDF files',type='pdf',accept_multiple_files=True) if mode=='Upload PDFs' else []
    if st.button('Build document index',type='primary'):
        try:
            with st.spinner('Extracting text and building retrieval indexes…'):
                docs=demo_docs() if mode=='Four benchmark papers' else [(f'upload{i}',u.name,None,u.getvalue()) for i,u in enumerate(uploads)]
                if not docs: raise ValueError('Select at least one PDF.')
                chunks=[]; skipped=[]
                for key,title,url,data in docs:
                    cc=chunk_pdf(data,key,title,url)
                    if not cc: skipped.append(title)
                    chunks.extend(cc)
                engine=Retrieval(chunks,embedding_model(device))
                st.session_state['engine']=engine; st.session_state['collection']=mode
                st.session_state.pop('last_answer',None); st.session_state.pop('search_result',None)
                if skipped: st.warning('No readable chunks: '+', '.join(skipped))
        except Exception as e: st.error(f'Index creation failed: {e}')
    engine=st.session_state.get('engine')
    if engine: st.success(f"Active: {st.session_state['collection']} · {len(engine.chunks)} chunks")

assistant,explorer,results,method=st.tabs(['Document assistant','Retrieval explorer','Experimental results','Methodology & limitations'])

def show_source(s,cited=False):
    with st.expander(f"[S{s['number']}] {s['title']} · PDF page {s['page']}"+(' · cited' if cited else '')):
        st.text(s['text'])
        if s['url']: st.markdown(f"[Open original PDF page]({s['url']})")

with assistant:
    st.subheader('Ask a question')
    q=st.text_area('Question',value='How does PatchCore reduce its memory bank size?',key='question')
    st.caption('Final evaluated configuration: hybrid retrieval, 8 passages, Qwen2.5-3B-Instruct, 320 output tokens.')
    if st.button('Generate answer',type='primary',disabled=engine is None):
        if not q.strip(): st.warning('Enter a question.')
        else:
            try:
                with st.spinner('Retrieving evidence and generating locally…'):
                    ids=engine.retrieve(q,'hybrid',k=8); sources=engine.sources(ids)
                    tok,model=language_model(device); start=time.perf_counter()
                    answer=generate(q,sources,tok,model,device); answer['seconds']=time.perf_counter()-start; answer['question']=q
                    st.session_state['last_answer']=answer
            except Exception as e: st.error(f'Generation failed: {e}')
    a=st.session_state.get('last_answer')
    if a:
        st.markdown('**Question:** '+a['question']); st.markdown(a['answer'])
        if a['answer'].rstrip('.')==ABSTAIN.rstrip('.'): st.info('Model abstained; relevant evidence may still exist.')
        elif a['valid_citation_indices']: st.info('Citation IDs resolve to retrieved passages; factual support requires verification.')
        else: st.warning('No valid citation IDs detected. Do not treat this answer as verified.')
        st.caption(f"Generation time: {a['seconds']:.2f} s (excludes model loading and retrieval)")
        for s in a['sources']: show_source(s,s['number'] in a['citation_ids'])
    if not engine: st.info('Build an index in the sidebar. The experimental results tab is available without model downloads.')

with explorer:
    st.subheader('Compare retrieval methods')
    query=st.text_input('Search question',value='How does Grad-CAM localize a class prediction?')
    k=st.slider('Passages per method',1,10,5)
    methods=st.multiselect('Methods',['bm25','dense','hybrid','rerank'],default=['bm25','dense','hybrid','rerank'])
    if st.button('Retrieve passages',disabled=engine is None):
        if not query.strip() or not methods: st.warning('Enter a question and select a method.')
        else:
            try:
                found={}
                for name in methods:
                    rr=rank_model(device) if name=='rerank' else None
                    start=time.perf_counter(); ids=engine.retrieve(query,name,k=k,reranker=rr)
                    found[name]=(time.perf_counter()-start,engine.sources(ids))
                st.session_state['search_result']=(query,found)
            except Exception as e: st.error(str(e))
    if st.session_state.get('search_result'):
        query0,found=st.session_state['search_result']; st.write(query0)
        for name,(elapsed,ss) in found.items():
            st.markdown(f'**{name.upper()} · {elapsed*1000:.1f} ms**')
            for s in ss: show_source(s)

with results:
    st.subheader('Original Colab experiments')
    st.caption('Four papers, 72 PDF pages, 433 chunks. Document-level retrieval metrics; not passage-level ground truth.')
    if (RESULTS/'retrieval_summary.csv').exists():
        df=pd.read_csv(RESULTS/'retrieval_summary.csv'); df['latency_ms']=df.pop('seconds')*1000
        st.dataframe(df.round(4),hide_index=True)
        st.bar_chart(df.set_index('method')[['mrr_at_5','doc_coverage_at_5']])
    st.subheader('Generation development and fresh-question evaluation')
    summary=pd.read_csv(RESULTS/'generation_summary.csv'); st.dataframe(summary,hide_index=True)
    st.caption('Original citation checker detects single IDs, not all grouped references. Citation indices do not measure factual grounding. Questions were reused during development; final questions are fresh but few.')
    for name in ['generation_review','generation_review_v2','generation_review_v3','final_generation_review']:
        f=RESULTS/(name+'.csv')
        if f.exists():
            with st.expander(name.replace('_',' ').title()): st.dataframe(pd.read_csv(f),hide_index=True)

with method:
    st.subheader('Method and limitations')
    st.markdown('**Pipeline:** page-preserving 130-word chunks with 30-word overlap → MiniLM normalized embeddings / FAISS inner product and BM25 → reciprocal rank fusion (constant 60) → optional cross-encoder reranking → deterministic local Qwen generation.\n\n**Limitations:** small four-paper corpus, document-level labels only, imperfect passage retrieval, answer omissions and incorrect abstentions. Citations are source pointers, not verification. PDF extraction may lose equations or reading order; scanned PDFs are not supported. Uploaded documents are untrusted text; the prompt is not a security guarantee. No external tools are called by the language model. The dashboard is a research prototype, not a production factuality system.\n\n**Provenance:** AI-assisted implementation and packaging; experiments executed in Colab by Omar Sawalha. The benchmark is preserved in the notebook. The dashboard uses the final V3 configuration for live answers.')
