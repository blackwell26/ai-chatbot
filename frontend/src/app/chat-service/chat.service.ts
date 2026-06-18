import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { BehaviorSubject, Observable } from 'rxjs';
import { finalize } from 'rxjs/operators';

export interface Turn {
  role: 'user' | 'assistant';
  content: string;
}

export interface ChatRequest {
  session_id?: string;
  message: string;
  history: Turn[];
}

export interface ChatResponse {
  session_id: string;
  reply: string;
  retrieval_used: boolean;
  retrieval_skipped?: boolean;
  no_context_found?: boolean;
  history_unavailable?: boolean;
}

const SESSION_KEY = 'chat_session_id';
const API_URL = '/api/v1/chat';

@Injectable({ providedIn: 'root' })
export class ChatService {
  readonly pending$ = new BehaviorSubject<boolean>(false);

  constructor(private http: HttpClient) {}

  get sessionId(): string | null {
    return sessionStorage.getItem(SESSION_KEY);
  }

  sendMessage(message: string, history: Turn[]): Observable<ChatResponse> {
    const body: ChatRequest = { message, history };
    const sid = this.sessionId;
    if (sid) body.session_id = sid;

    this.pending$.next(true);
    return this.http.post<ChatResponse>(API_URL, body).pipe(
      finalize(() => this.pending$.next(false))
    );
  }

  storeSessionId(id: string): void {
    sessionStorage.setItem(SESSION_KEY, id);
  }

  newConversation(): void {
    sessionStorage.removeItem(SESSION_KEY);
  }
}
