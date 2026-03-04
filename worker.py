import os
import torch
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)
from langchain_core.prompts import PromptTemplate  # Updated import per deprecation notice
from langchain.chains import RetrievalQA

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from langchain_community.document_loaders import PyPDFLoader  # New import path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma  # New import path
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline


#from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
# Check for GPU availability and set the appropriate device for computation.
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Global variables
conversation_retrieval_chain = None
chat_history = []
llm_hub = None
embeddings = None
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1")

# Function to initialize the language model and its embeddings
# here i chaneg the model to mistral 7b and update the parameters as per the model requirements
def init_llm():
    global llm_hub, embeddings
     

    

    logger.info("Initializing Mistral and embeddings...")
    pipe = pipeline( # pipeline here doesnt understand [INST] and [/INST] so we need to change the prompt template accordingly
    "text-generation",
    model="mistralai/Mistral-7B-Instruct-v0.1",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device=0 if torch.cuda.is_available() else -1,
    return_full_text=False
                                                )


    #pipeline = engine

    #HuggingFacePipeline = adapter 🔌  so langchain adapt the piepline for the langchain to use 

    #LangChain = car 


    llm_hub = HuggingFacePipeline(pipeline=pipe)





    #Initialize embeddings using a pre-trained model to represent the text data.  here is the embeddings initilisation 
    # so it can be used to create vector store and do retrieval 
    # this embedding is used for both the prompt and the document chunks to create a common vector space for similarity search.
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={"device": DEVICE} ) 
    
    logger.debug("Embeddings initialized with model device: %s", DEVICE)

# Function to process a PDF document
def process_document(document_path):
    global conversation_retrieval_chain

    logger.info("Loading document from path: %s", document_path)
    # Load the document
    loader = PyPDFLoader(document_path)
    documents = loader.load()
    logger.debug("Loaded %d document(s)", len(documents))
  
    # Split the document into chunks, set chunk_size=1024, and chunk_overlap=64. assign it to variable text_splitter
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=64)
    texts = text_splitter.split_documents(documents)
    logger.debug("Document split into %d text chunks", len(texts))

    # Create an embeddings database using Chroma from the split text chunks.
    logger.info("Initializing Chroma vector store from documents...")
    db = Chroma.from_documents(texts, embedding=embeddings)
    logger.debug("Chroma vector store initialized.")


   


    # Optional: Log available collections if accessible (this may be internal API)
    try:
        collections = db._client.list_collections()  # _client is internal; adjust if needed
        logger.debug("Available collections in Chroma: %s", collections)
    except Exception as e:
        logger.warning("Could not retrieve collections from Chroma: %s", e)
    
    # Define a prompt template for the RetrievalQA chain. This template will guide the model on how to use the retrieved context to answer the user's 
    prompt_template = """<s>[INST] Use the following context to answer the questions. Give only the answer,

    Context: {context}

    Question: {question} [/INST]"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    conversation_retrieval_chain = RetrievalQA.from_chain_type(
    llm=llm_hub,
    chain_type="stuff",
    retriever=db.as_retriever(search_type="mmr", search_kwargs={'k': 6, 'lambda_mult': 0.25}),
    return_source_documents=False,
    input_key="question",
    chain_type_kwargs={"prompt": prompt}  # ← uncomment and use this
    )


    # Build the QA chain, which utilizes the LLM and retriever for answering questions. 
    conversation_retrieval_chain = RetrievalQA.from_chain_type(
        llm=llm_hub, # the LLM 
        chain_type="stuff", #Take all retrieved chunks → STUFF them into the prompt

        retriever=db.as_retriever(search_type="mmr", search_kwargs={'k': 6, 'lambda_mult': 0.25}),
        #k=6 return 6 chunks , mmr (Maximum Marginal Relevance) , not just similar results, but also diverse
        
        return_source_documents=False, # return the source documents that were retrieved along with the answer. This can be useful for debugging or for providing additional context to the user.
        input_key="question", # the key in the input dictionary that contains the user's question. The chain will look for this key when processing the input and use its value as the question to answer.
        
        chain_type_kwargs={"prompt": prompt}  # if you are using a prompt template, uncomment this part
    )
    logger.info("RetrievalQA chain created successfully.")
    
# Function to process a user prompt
def process_prompt(prompt):
    global conversation_retrieval_chain, chat_history

    output = conversation_retrieval_chain.invoke({"question": prompt, "chat_history": chat_history})
    answer = output["result"]

    # Strip anything before [/INST] in case the model echoes the prompt
    #if "[/INST]" in answer:
    #   answer = answer.split("[/INST]")[-1].strip()

    chat_history.append((prompt, answer))  
    return answer

# Initialize the language model
init_llm()
logger.info("LLM and embeddings initialization complete.")
