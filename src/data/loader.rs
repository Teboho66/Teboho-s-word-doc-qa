use docx_rs::*;
use std::fs;

pub fn load_docx(path: &str) -> Result<String, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    let docx = read_docx(&bytes)?;
    let mut text = String::new();
    for child in &docx.document.children {
        extract_child(child, &mut text);
    }
    Ok(text.trim().to_string())
}

fn extract_child(child: &DocumentChild, text: &mut String) {
    match child {
        DocumentChild::Paragraph(para) => {
            let mut line = String::new();
            for pc in &para.children {
                match pc {
                    ParagraphChild::Run(run) => {
                        for rc in &run.children {
                            if let RunChild::Text(t) = rc {
                                line.push_str(&t.text);
                                line.push(' ');
                            }
                        }
                    }
                    _ => {}
                }
            }
            let line = line.trim().to_string();
            if !line.is_empty() {
                text.push_str(&line);
                text.push('\n');
            }
        }
        DocumentChild::Table(table) => {
            for row in &table.rows {
                if let TableChild::TableRow(tr) = row {
                    for cell in &tr.cells {
                        if let TableRowChild::TableCell(tc) = cell {
                            for tcc in &tc.children {
                                if let TableCellContent::Paragraph(para) = tcc {
                                    let mut cell_text = String::new();
                                    for pc in &para.children {
                                        if let ParagraphChild::Run(run) = pc {
                                            for rc in &run.children {
                                                if let RunChild::Text(t) = rc {
                                                    cell_text.push_str(&t.text);
                                                    cell_text.push(' ');
                                                }
                                            }
                                        }
                                    }
                                    let cell_text = cell_text.trim().to_string();
                                    if !cell_text.is_empty() {
                                        text.push_str(&cell_text);
                                        text.push('\t');
                                    }
                                }
                            }
                        }
                    }
                    text.push('\n');
                }
            }
        }
        _ => {}
    }
}

pub fn load_all_documents(dir: &str) -> Vec<(String, String)> {
    let mut documents = Vec::new();
    let entries = fs::read_dir(dir).expect("Cannot read document directory");
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("docx") {
            let fname = path.file_name().unwrap().to_str().unwrap().to_string();
            match load_docx(path.to_str().unwrap()) {
                Ok(text) => {
                    println!("  Loaded: {} ({} chars)", fname, text.len());
                    if text.len() < 300 {
                        println!("  Content preview: {:?}", &text[..text.len().min(200)]);
                    }
                    documents.push((fname, text));
                }
                Err(e) => eprintln!("  Failed to load {}: {}", fname, e),
            }
        }
    }
    documents
}
