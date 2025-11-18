"""
Grobid client for PDF extraction and parsing
"""

import re
import requests
import xml.etree.ElementTree as ET
from typing import Dict, List
from config import GROBID_BASE_URL, GROBID_TIMEOUT


class GrobidCloudClient:
    """Client for Grobid cloud service"""
    
    def __init__(self, base_url: str = GROBID_BASE_URL):
        self.base_url = base_url
        self.ns = {'tei': 'http://www.tei-c.org/ns/1.0'}
    
    def is_available(self) -> bool:
        """Check if Grobid service is available"""
        try:
            response = requests.get(f"{self.base_url}/api/isalive", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def extract_fulltext_metadata(self, pdf_path: str) -> Dict:
        """Extract metadata and full text from PDF"""
        with open(pdf_path, 'rb') as f:
            response = requests.post(
                f"{self.base_url}/api/processFulltextDocument",
                files={'input': f},
                data={
                    'consolidateHeader': '1',
                    'consolidateCitations': '0',
                    'includeRawCitations': '0'
                },
                timeout=GROBID_TIMEOUT
            )
        
        if response.status_code != 200:
            raise Exception(f"GROBID error: {response.status_code}")
        
        return self._parse_xml(response.text)
    
    def _parse_xml(self, xml_text: str) -> Dict:
        """Parse Grobid XML output"""
        try:
            root = ET.fromstring(xml_text)
            
            metadata = {
                'title': self._extract_title(root),
                'authors': self._extract_authors(root),
                'abstract': self._extract_abstract(root),
                'keywords': self._extract_keywords(root),
                'year': self._extract_year(root),
                'doi': self._extract_doi(root),
                'journal': self._extract_journal(root),
                'sections': self._extract_main_sections(root),
                'references': self._extract_references(root),
                'tables': self._extract_tables(root),
                'figures': self._extract_figures(root)
            }
            
            # Add section shortcuts
            sections = metadata['sections']
            metadata['introduction'] = sections.get('introduction', '')
            metadata['methods'] = sections.get('methods', '')
            metadata['results'] = sections.get('results', '')
            metadata['discussion'] = sections.get('discussion', '')
            metadata['conclusion'] = sections.get('conclusion', '')
            
            return metadata
        
        except ET.ParseError:
            return self._empty_metadata()
    
    def _extract_title(self, root: ET.Element) -> str:
        """Extract paper title"""
        title_elem = root.find('.//tei:titleStmt/tei:title[@type="main"]', self.ns)
        if title_elem is None:
            title_elem = root.find('.//tei:titleStmt/tei:title', self.ns)
        if title_elem is not None:
            return ''.join(title_elem.itertext()).strip()
        return ""
    
    def _extract_authors(self, root: ET.Element) -> List[str]:
        """Extract author names"""
        authors = []
        for author in root.findall('.//tei:sourceDesc//tei:author', self.ns):
            persName = author.find('.//tei:persName', self.ns)
            if persName is not None:
                forename = persName.find('.//tei:forename[@type="first"]', self.ns)
                surname = persName.find('.//tei:surname', self.ns)
                if forename is not None and surname is not None:
                    full_name = f"{forename.text} {surname.text}"
                    authors.append(full_name)
        return authors
    
    def _extract_abstract(self, root: ET.Element) -> str:
        """Extract abstract"""
        abstract_elem = root.find('.//tei:profileDesc/tei:abstract', self.ns)
        if abstract_elem is not None:
            abstract_text = ' '.join(abstract_elem.itertext())
            return re.sub(r'\s+', ' ', abstract_text).strip()
        return ""
    
    def _extract_keywords(self, root: ET.Element) -> List[str]:
        """Extract keywords"""
        keywords = []
        for keyword in root.findall('.//tei:keywords/tei:term', self.ns):
            if keyword.text:
                keywords.append(keyword.text.strip())
        return keywords
    
    def _extract_year(self, root: ET.Element) -> str:
        """Extract publication year"""
        date_elem = root.find('.//tei:publicationStmt/tei:date[@type="published"]', self.ns)
        if date_elem is None:
            date_elem = root.find('.//tei:publicationStmt/tei:date', self.ns)
        if date_elem is not None:
            when = date_elem.get('when', '')
            if when:
                return when[:4]
            date_text = date_elem.text or ""
            year_match = re.search(r'\b(19|20)\d{2}\b', date_text)
            if year_match:
                return year_match.group(0)
        return ""
    
    def _extract_doi(self, root: ET.Element) -> str:
        """Extract DOI"""
        doi_elem = root.find('.//tei:idno[@type="DOI"]', self.ns)
        if doi_elem is not None and doi_elem.text:
            return doi_elem.text.strip()
        return ""
    
    def _extract_journal(self, root: ET.Element) -> str:
        """Extract journal name"""
        journal_elem = root.find('.//tei:monogr/tei:title', self.ns)
        if journal_elem is not None:
            return journal_elem.text or ""
        return ""
    
    def _extract_main_sections(self, root: ET.Element) -> Dict[str, str]:
        """Extract main paper sections"""
        sections = {
            'introduction': [],
            'methods': [],
            'results': [],
            'discussion': [],
            'conclusion': []
        }
        current_section = None
        
        for div in root.findall('.//tei:text/tei:body//tei:div', self.ns):
            head = div.find('.//tei:head', self.ns)
            if head is not None and head.text:
                heading = head.text.strip().lower()
                if 'introduction' in heading or 'background' in heading:
                    current_section = 'introduction'
                elif 'method' in heading or 'material' in heading or 'data' in heading:
                    current_section = 'methods'
                elif 'result' in heading or 'finding' in heading:
                    current_section = 'results'
                elif 'discussion' in heading:
                    current_section = 'discussion'
                elif 'conclusion' in heading:
                    current_section = 'conclusion'
            
            if current_section:
                for p in div.findall('.//tei:p', self.ns):
                    text = ' '.join(p.itertext()).strip()
                    text = re.sub(r'\s+', ' ', text)
                    if text:
                        sections[current_section].append(text)
        
        return {k: '\n\n'.join(v) for k, v in sections.items() if v}
    
    def _extract_references(self, root: ET.Element) -> List[Dict]:
        """Extract references"""
        references = []
        for bibl in root.findall('.//tei:listBibl/tei:biblStruct', self.ns):
            ref = {}
            title = bibl.find('.//tei:analytic/tei:title', self.ns)
            if title is not None:
                ref['title'] = ''.join(title.itertext()).strip()
            
            ref_authors = []
            for author in bibl.findall('.//tei:analytic/tei:author', self.ns):
                persName = author.find('.//tei:persName', self.ns)
                if persName is not None:
                    surname = persName.find('.//tei:surname', self.ns)
                    if surname is not None and surname.text:
                        ref_authors.append(surname.text)
            ref['authors'] = ref_authors
            
            date = bibl.find('.//tei:imprint/tei:date', self.ns)
            if date is not None:
                ref['year'] = date.get('when', '')[:4]
            
            if ref:
                references.append(ref)
        return references
    
    def _extract_tables(self, root: ET.Element) -> List[Dict]:
        """Extract tables"""
        tables = []
        for figure in root.findall('.//tei:figure[@type="table"]', self.ns):
            table_id = figure.get('xml:id', f'table_{len(tables)}')
            
            table_head = figure.find('.//tei:head', self.ns)
            table_title = table_head.text if table_head is not None else 'Table'
            
            table_desc = figure.find('.//tei:figDesc', self.ns)
            table_description = ''.join(table_desc.itertext()).strip() if table_desc is not None else ''
            
            table_content = ""
            table_elem = figure.find('.//tei:table', self.ns)
            if table_elem is not None:
                rows = table_elem.findall('.//tei:row', self.ns)
                for row in rows:
                    cells = row.findall('.//tei:cell', self.ns)
                    row_data = []
                    for cell in cells:
                        cell_text = ''.join(cell.itertext()).strip()
                        row_data.append(cell_text)
                    if row_data:
                        table_content += " | ".join(row_data) + "\n"
            
            if not table_content:
                table_content = ''.join(figure.itertext()).strip()
            
            if table_content or table_title:
                tables.append({
                    'id': table_id,
                    'title': table_title,
                    'description': table_description,
                    'content': table_content
                })
        return tables
    
    def _extract_figures(self, root: ET.Element) -> List[Dict]:
        """Extract figures"""
        figures = []
        for figure in root.findall('.//tei:figure', self.ns):
            if figure.get('type') == 'table':
                continue
            
            fig_id = figure.get('xml:id', f'fig_{len(figures)}')
            fig_head = figure.find('.//tei:head', self.ns)
            fig_title = fig_head.text if fig_head is not None else 'Figure'
            fig_desc = figure.find('.//tei:figDesc', self.ns)
            fig_description = ''.join(fig_desc.itertext()).strip() if fig_desc is not None else ''
            
            if fig_title or fig_description:
                figures.append({
                    'id': fig_id,
                    'title': fig_title,
                    'description': fig_description
                })
        return figures
    
    def _empty_metadata(self) -> Dict:
        """Return empty metadata structure"""
        return {
            'title': '',
            'authors': [],
            'abstract': '',
            'keywords': [],
            'year': '',
            'doi': '',
            'journal': '',
            'sections': {},
            'references': [],
            'tables': [],
            'figures': [],
            'introduction': '',
            'methods': '',
            'results': '',
            'discussion': '',
            'conclusion': ''
        }